//! Operators that compute each element from those at the same place.

use super::{Call, ends, is_unsigned, spread};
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
    let count = call.elements(&shape)?;
    let spread_to = |array: &Array| -> Result<Numbers> {
        // One tensor can be here any number of times.
        call.room.work(count.saturating_add(array.len()))?;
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

/// `rewrite::FLOATS`: the input, if it is of floats.
pub(super) fn only_floats(call: &Call) -> Result<Vec<Value>> {
    let kind = call.array(0)?.element_type();
    if !kind.is_float() {
        return Err(call.invalid(format!("an input of {kind}, needs floats")));
    }
    let short = matches!(kind, ElementType::Float16 | ElementType::BFloat16);
    let wide = short && call.flag("wide", false)?;
    cast_to(call, if wide { ElementType::Float32 } else { kind })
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

/// An integer plus a finite number, without what is behind the point then: as a cast of the sum,
/// which an f64 need not hold.
fn moved(x: i128, by: f64) -> i128 {
    let sum = x.saturating_add(by.trunc() as i128);
    match by.fract() {
        rest if rest < 0.0 && sum > 0 => sum - 1,
        rest if rest > 0.0 && sum < 0 => sum + 1,
        _ => sum,
    }
}

/// What the operators of `unary` that take integers make of them; `None` for the others.
fn unary_integers(call: &Call, array: &Array, v: Vec<i128>) -> Result<Option<Vec<i128>>> {
    let v = v.into_iter();
    Ok(Some(match call.node.op.as_str() {
        // Since operator set 14.
        "Relu" => v.map(|v| v.max(0)).collect(),
        "Abs" => v.map(i128::abs).collect(),
        "Neg" if is_unsigned(array.element_type()) => {
            return Err(call.invalid(format!(
                "an input of {}, needs floats or signed integers",
                array.element_type()
            )));
        }
        "Neg" => v.map(|v| -v).collect(),
        "Sign" => v.map(i128::signum).collect(),
        "Shrink" => {
            let (bias, bound) = (call.float("bias", 0.0)?, call.float("lambd", 0.5)?);
            if !bias.is_finite() || !bound.is_finite() {
                return Err(call.unsupported("integers with a bias or lambd that is not finite"));
            }
            let (low, high) = ((-bound).ceil() as i128, bound.floor() as i128);
            let (min, max) = ends(array.element_type());
            v.map(|v| match v {
                v if v < low => moved(v, bias).clamp(min, max),
                v if v > high => moved(v, -bias).clamp(min, max),
                _ => 0,
            })
            .collect()
        }
        _ => return Ok(None),
    }))
}

/// Whether a Gelu is the approximation.
fn by_tanh(call: &Call) -> Result<bool> {
    match call.text("approximate", "none")? {
        "none" => Ok(false),
        "tanh" => Ok(true),
        other => Err(call.invalid(format!("approximate {other:?}"))),
    }
}

pub(crate) fn gelu(x: f64, by_tanh: bool) -> f64 {
    let inside = match by_tanh {
        true => ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh(),
        false => erf(x / std::f64::consts::SQRT_2),
    };
    0.5 * x * (1.0 + inside)
}

/// GeGLU and SwiGLU: the second input times an activation of the first.
pub(super) fn gated(call: &Call) -> Result<Vec<Value>> {
    let (gate, value) = (call.array(0)?, call.array(1)?);
    if (gate.element_type(), gate.shape()) != (value.element_type(), value.shape()) {
        return Err(call.invalid(format!(
            "inputs of {} {:?} and {} {:?}",
            gate.element_type(),
            gate.shape(),
            value.element_type(),
            value.shape()
        )));
    }
    call.elements(gate.shape())?;
    let (mut gates, values) = (call.floats(0)?, call.floats(1)?);
    let pairs = gates.iter_mut().zip(values);
    if call.node.op == "GeGLU" {
        let by_tanh = by_tanh(call)?;
        pairs.for_each(|(a, b)| *a = gelu(*a, by_tanh) * b);
    } else {
        let alpha = call.float("alpha", 1.0)?;
        pairs.for_each(|(a, b)| *a = *a / (1.0 + (-alpha * *a).exp()) * b);
    }
    call.result(gate, gate.shape().to_vec(), gates)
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
    // An attribute of another operator is not read, whatever it holds.
    let own = |of: &str, name: &str, default: f32| match op == of {
        true => call.float(name, default),
        false => Ok(f64::from(default)),
    };
    let alpha = match op {
        "HardSigmoid" => call.float("alpha", 0.2)?,
        "LeakyRelu" => call.float("alpha", 0.01)?,
        "Selu" => call.float("alpha", 1.673_263_2)?,
        "Elu" | "Celu" | "Swish" | "ThresholdedRelu" => call.float("alpha", 1.0)?,
        _ => 1.0,
    };
    let beta = own("HardSigmoid", "beta", 0.5)?;
    let gamma = own("Selu", "gamma", 1.050_701)?;
    let bias = own("Shrink", "bias", 0.0)?;
    let bound = own("Shrink", "lambd", 0.5)?;
    let by_tanh = op == "Gelu" && by_tanh(call)?;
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
        // No product for an x of 0 or more: 0 times an infinite alpha is not a number.
        "Elu" => {
            if x < 0.0 {
                alpha * x.exp_m1()
            } else {
                x
            }
        }
        "Selu" => gamma * if x < 0.0 { alpha * x.exp_m1() } else { x },
        "Celu" => {
            // Not `min`, which drops a NaN.
            let low = alpha * (x / alpha).exp_m1();
            x.max(0.0) + if low > 0.0 { 0.0 } else { low }
        }
        "Gelu" => gelu(x, by_tanh),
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
            // No product for an x of 0 or more, as in Elu.
            let made = pairs.map(|(x, slope)| if x < 0.0 { x * slope } else { x });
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
    use crate::onnx::cpu::tests::{needs_room, run, run_in, wrong, wrong_for};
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

    /// The only output of a node of floats with attributes.
    fn floats(op: &str, x: &[f64], attributes: &[Attr]) -> Vec<f64> {
        let made = run(22, op, &[value(x)], attributes).unwrap();
        made.to_vec().unwrap()
    }

    fn close(op: &str, x: f64, attributes: &[Attr], expected: f64) {
        let found = floats(op, &[x], attributes)[0];
        let near = (found - expected).abs() <= 1e-14 * expected.abs();
        assert!(near, "{op} of {x}: {found:?}, not {expected:?}");
    }

    #[test]
    fn functions_of_floats() {
        // From Python's math, and the formulas of ONNX with their defaults.
        for (op, x, expected) in [
            ("Expm1", 1e-10, 1.00000000005e-10),
            ("Log1p", 1e-10, 9.9999999995e-11),
            ("Sin", 0.5, 0.479425538604203),
            ("Cos", 0.5, 0.8775825618903728),
            ("Tan", 0.5, 0.5463024898437905),
            ("Asin", 0.5, std::f64::consts::FRAC_PI_6),
            ("Acos", 0.5, std::f64::consts::FRAC_PI_3),
            ("Atan", 0.5, 0.4636476090008061),
            ("Sinh", 0.5, 0.5210953054937474),
            ("Cosh", 0.5, 1.1276259652063807),
            ("Asinh", 0.5, 0.48121182505960347),
            ("Acosh", 1.5, 0.9624236501192069),
            ("Atanh", 0.5, 0.5493061443340549),
            ("Elu", -1.0, -0.6321205588285577),
            ("Elu", 2.0, 2.0),
            // The alpha and gamma of Selu are floats of 32 bits.
            ("Selu", -1.0, -1.1113307412864784),
            ("Selu", 2.0, 2.1014020442962646),
            ("Celu", -1.0, -0.6321205588285577),
            ("Celu", 2.0, 2.0),
            ("Gelu", 0.5, 0.3457312306370065),
            ("Mish", 0.5, 0.3752452113048951),
            ("Swish", 0.5, 0.3112296656009273),
            ("Softsign", -3.0, -0.75),
            ("ThresholdedRelu", 1.5, 1.5),
            ("Shrink", 2.0, 2.0),
            ("Ceil", -1.5, -1.0),
            ("Floor", -1.5, -2.0),
            ("Abs", -1.5, 1.5),
            ("Neg", -1.5, 1.5),
            ("Sign", -1.5, -1.0),
        ] {
            close(op, x, &[], expected);
        }
    }

    #[test]
    fn large_and_infinite_arguments() {
        // Their squares do not fit a float of 64 bits.
        close("Asinh", -1e300, &[], -691.4686750787736);
        close("Acosh", 1e300, &[], 691.4686750787737);
        close("Acosh", f64::MAX, &[], 710.4758600739439);
        let ends = [-1.0, 1.0];
        let infinite = [f64::NEG_INFINITY, f64::INFINITY];
        assert_eq!(floats("Atanh", &ends, &[]), infinite);
        for (op, x) in [("Asin", 2.0), ("Acosh", 0.5), ("Atanh", 2.0)] {
            assert!(floats(op, &[x], &[])[0].is_nan(), "{op}");
        }
    }

    #[test]
    fn attributes_of_activations() {
        let alpha = [Attr::Float("alpha", 2.0)];
        close("Elu", -1.0, &alpha, -1.2642411176571153);
        close("Celu", -1.0, &alpha, -0.7869386805747333);
        close("Swish", 0.5, &alpha, 0.36552928931500245);
        let selu = [Attr::Float("alpha", 2.0), Attr::Float("gamma", 3.0)];
        close("Selu", -1.0, &selu, -3.792723352971346);
        // The bound itself is not above it.
        let x = [0.5, 1.0, 1.5, 2.0, 2.5];
        let found = floats("ThresholdedRelu", &x, &[]);
        assert_eq!(found, [0.0, 0.0, 1.5, 2.0, 2.5]);
        let found = floats("ThresholdedRelu", &x, &alpha);
        assert_eq!(found, [0.0, 0.0, 0.0, 0.0, 2.5]);
        let x = [-3.0, -2.0, -0.5, 0.0, 0.5, 2.0, 3.0];
        let found = floats("Shrink", &x, &[]);
        assert_eq!(found, [-3.0, -2.0, 0.0, 0.0, 0.0, 2.0, 3.0]);
        let both = [Attr::Float("bias", 1.5), Attr::Float("lambd", 2.0)];
        let found = floats("Shrink", &x, &both);
        assert_eq!(found, [-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5]);
    }

    #[test]
    fn a_zero_is_not_multiplied_by_an_infinity() {
        let x = [0.0, -0.0, 2.0, f64::NAN];
        let alpha = [Attr::Float("alpha", f32::INFINITY)];
        let found = floats("Elu", &x, &alpha);
        assert_eq!(found[..3], [0.0, 0.0, 2.0]);
        assert!(
            found[1].is_sign_negative() && found[3].is_nan(),
            "{found:?}"
        );
        // Selu gives gamma times x.
        let found = floats("Selu", &x, &alpha);
        let gamma = f64::from(1.050_701f32);
        assert_eq!(found[..3], [0.0, 0.0, 2.0 * gamma]);
        assert!(found[3].is_nan(), "{found:?}");
        let slope = value(&[f64::INFINITY]);
        let found = made::<f64>("PRelu", &[value(&x), slope]);
        assert_eq!(found[..3], [0.0, 0.0, 2.0]);
        assert!(found[3].is_nan(), "{found:?}");
    }

    #[test]
    fn attributes_of_other_operators_are_not_read() {
        let stray = ["alpha", "beta", "gamma", "bias", "lambd"].map(|name| Attr::Int(name, 1));
        for op in ["Sin", "Relu", "HardSwish", "Gelu"] {
            run(22, op, &[value(&[1.0f32])], &stray).unwrap();
        }
    }

    #[test]
    fn celu_with_a_nan_or_a_negative_alpha() {
        assert!(floats("Celu", &[f64::NAN], &[])[0].is_nan());
        let negative = [Attr::Float("alpha", -2.0)];
        close("Celu", 1.0, &negative, 1.0);
        close("Celu", -1.0, &negative, -1.2974425414002564);
    }

    #[test]
    fn gelu_exact_or_by_tanh() {
        let text = |text| [Attr::Str("approximate", text)];
        close("Gelu", 0.5, &text("none"), 0.3457312306370065);
        close("Gelu", 0.5, &text("tanh"), 0.34571400982514394);
        let x = [value(&[0.5f32])];
        for other in ["", "Tanh", "erf"] {
            let what = wrong(20, "Gelu", &x, &text(other));
            assert!(what.contains("approximate"), "{what}");
        }
    }

    #[test]
    fn round_to_even_and_the_sign_of_a_nan() {
        let x = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.7];
        let found = floats("Round", &x, &[]);
        assert_eq!(found, [-2.0, -2.0, -0.0, 0.0, 2.0, 2.0, 3.0]);
        let x = [f64::NAN, f64::NEG_INFINITY, -0.0, 0.0, 7.0];
        let found = floats("Sign", &x, &[]);
        assert!(found[0].is_nan(), "{found:?}");
        assert_eq!(found[1..], [-1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn activations_of_integers() {
        let x = [value(&[-3i8, 0, 5, -128])];
        assert_eq!(made::<i8>("Abs", &x), [3, 0, 5, -128]);
        assert_eq!(made::<i8>("Neg", &x), [3, 0, -5, -128]);
        assert_eq!(made::<i8>("Sign", &x), [-1, 0, 1, -1]);
        assert_eq!(made::<i8>("Shrink", &x), [-3, 0, 5, -128]);
        let smallest = [value(&[i64::MIN])];
        assert_eq!(made::<i64>("Abs", &smallest), [i64::MIN]);
        assert_eq!(made::<i64>("Neg", &smallest), [i64::MIN]);
        let large = [value(&[0, u64::MAX])];
        assert_eq!(made::<u64>("Abs", &large), [0, u64::MAX]);
        assert_eq!(made::<u64>("Sign", &large), [0, 1]);
        assert_eq!(made::<u64>("Shrink", &large), [0, u64::MAX]);
        for odd in [
            value(&[1u8]),
            value(&[1u16]),
            value(&[1u32]),
            value(&[1u64]),
        ] {
            let what = wrong(13, "Neg", &[odd], &[]);
            assert!(what.contains("signed integers"), "{what}");
        }
    }

    #[test]
    fn other_functions_refuse_integers_bools_and_strings() {
        let floats_only = [
            "Ceil",
            "Floor",
            "Round",
            "Expm1",
            "Log1p",
            "Sin",
            "Cos",
            "Tan",
            "Asin",
            "Acos",
            "Atan",
            "Sinh",
            "Cosh",
            "Asinh",
            "Acosh",
            "Atanh",
            "Elu",
            "Selu",
            "Celu",
            "Gelu",
            "Mish",
            "Swish",
            "Softsign",
            "ThresholdedRelu",
        ];
        for op in floats_only {
            wrong(22, op, &[value(&[1i32])], &[]);
        }
        let any_number = ["Abs", "Neg", "Sign", "Shrink", "Sum", "Mean"];
        for odd in [value(&[true]), texts(&["1"])] {
            for op in floats_only.iter().chain(&any_number) {
                wrong(22, op, std::slice::from_ref(&odd), &[]);
            }
            wrong(16, "PRelu", &[odd.clone(), odd], &[]);
        }
    }

    #[test]
    fn shrink_of_integers_is_exact() {
        let shrink = |x: Value, bias: f32, bound: f32| {
            let both = [Attr::Float("bias", bias), Attr::Float("lambd", bound)];
            run(13, "Shrink", &[x], &both).unwrap()
        };
        let beyond = (1i64 << 60) + 1;
        let x = value(&[-beyond, beyond]);
        let found = shrink(x.clone(), 1.0, 0.5).to_vec::<i64>().unwrap();
        assert_eq!(found, [-(1 << 60), 1 << 60]);
        let found = shrink(x, 0.5, 0.5).to_vec::<i64>().unwrap();
        assert_eq!(found, [-(1 << 60), 1 << 60]);
        // Towards 0: 1 - 1.5 and -1 + 1.5 are gone.
        let x = value(&[-3i32, -1, 1, 3]);
        let found = shrink(x, 1.5, 0.5).to_vec::<i32>().unwrap();
        assert_eq!(found, [-1, 0, 0, 1]);
        // A bound that is no integer.
        let x = value(&[-2i32, -1, 1, 2]);
        let found = shrink(x, 0.0, 1.5).to_vec::<i32>().unwrap();
        assert_eq!(found, [-2, 0, 0, 2]);
        for odd in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for name in ["bias", "lambd"] {
                let inputs = [value(&[1i32])];
                let made = run(13, "Shrink", &inputs, &[Attr::Float(name, odd)]);
                assert!(matches!(made, Err(Error::Unsupported(_))), "{made:?}");
            }
        }
    }

    #[test]
    fn shrink_of_integers_stops_at_the_ends_of_their_type() {
        // As a cast of the sum does.
        let shrink = |x: Value, bias: f32| {
            let bias = [Attr::Float("bias", bias)];
            run(13, "Shrink", &[x], &bias).unwrap()
        };
        let found = shrink(value(&[1u8, 200]), 2.0);
        assert_eq!(found.to_vec::<u8>().unwrap(), [0, 198]);
        let found = shrink(value(&[-100i8, 100]), -100.0);
        assert_eq!(found.to_vec::<i8>().unwrap(), [-128, 127]);
        // Larger than any integer we compute with.
        let found = shrink(value(&[-1i64, 1]), f32::MAX);
        assert_eq!(found.to_vec::<i64>().unwrap(), [i64::MAX, i64::MIN]);
        let found = shrink(value(&[-1i64, 1]), -f32::MAX);
        assert_eq!(found.to_vec::<i64>().unwrap(), [i64::MIN, i64::MAX]);
        let found = shrink(value(&[1, u64::MAX]), -f32::MAX);
        assert_eq!(found.to_vec::<u64>().unwrap(), [u64::MAX, u64::MAX]);
    }

    #[test]
    fn sum_and_mean_of_one_or_many() {
        let a = value(&[1.0f32, 2.0]);
        let b: Value = Array::new(&[2, 1], &[10.0f32, 20.0]).unwrap().into();
        let c = value(&[100.0f32]);
        for op in ["Sum", "Mean"] {
            assert_eq!(made::<f32>(op, std::slice::from_ref(&a)), [1.0, 2.0]);
        }
        let all = [a.clone(), b, c];
        let sum = run(13, "Sum", &all, &[]).unwrap();
        assert_eq!(sum.shape(), [2, 2]);
        assert_eq!(sum.to_vec::<f32>().unwrap(), [111.0, 112.0, 121.0, 122.0]);
        let mean = run(13, "Mean", &all, &[]).unwrap();
        assert_eq!(mean.shape(), [2, 2]);
        let thirds = [37.0, 112.0 / 3.0, 121.0 / 3.0, 122.0 / 3.0];
        assert_eq!(mean.to_vec::<f32>().unwrap(), thirds);
        for op in ["Sum", "Mean"] {
            for odd in [value(&[1i32]), value(&[1u64])] {
                let what = wrong(13, op, &[odd.clone(), odd], &[]);
                assert!(what.contains("needs floats"), "{what}");
            }
            wrong(13, op, &[a.clone(), value(&[1.0f64])], &[]);
            wrong(13, op, &[a.clone(), value(&[1.0f32, 2.0, 3.0])], &[]);
            wrong(13, op, &[], &[]);
        }
    }

    #[test]
    fn p_relu_spreads_the_slope_alone() {
        let x: Value = Array::new(&[2, 2], &[-1.0f32, 2.0, -3.0, -4.0])
            .unwrap()
            .into();
        let made_of = |slope: Value| run(16, "PRelu", &[x.clone(), slope], &[]).unwrap();
        let found = made_of(value(&[2.0f32, 10.0]));
        assert_eq!(found.shape(), [2, 2]);
        assert_eq!(found.to_vec::<f32>().unwrap(), [-2.0, 2.0, -6.0, -40.0]);
        let found = made_of(value(&[0.5f32]));
        assert_eq!(found.to_vec::<f32>().unwrap(), [-0.5, 2.0, -1.5, -2.0]);
        // Neither to more dimensions than x has, nor to longer ones.
        let slopes = Array::new(&[1, 2, 2], &[0.0f32; 4]).unwrap().into();
        for slope in [slopes, value(&[0.0f32; 3]), value(&[0.0f64])] {
            wrong(16, "PRelu", &[x.clone(), slope], &[]);
        }
        let one = value(&[1.0f32]);
        wrong(16, "PRelu", &[one, value(&[1.0f32, 2.0])], &[]);
        let nan = [value(&[f32::NAN]), value(&[2.0f32])];
        assert!(made::<f32>("PRelu", &nan)[0].is_nan());
    }

    #[test]
    fn p_relu_of_integers_wraps() {
        let x = value(&[-100i8, -128, 100]);
        let slope = value(&[2i8, -1, 2]);
        assert_eq!(made::<i8>("PRelu", &[x, slope]), [56, -128, 100]);
        let inputs = [value(&[i64::MIN]), value(&[i64::MIN])];
        assert_eq!(made::<i64>("PRelu", &inputs), [0]);
        let inputs = [value(&[0, u64::MAX]), value(&[u64::MAX, u64::MAX])];
        assert_eq!(made::<u64>("PRelu", &inputs), [0, u64::MAX]);
    }

    #[test]
    fn activations_need_room() {
        let (floats, ints) = (long_column(), column::<i64>(1000));
        for (op, x) in [("Gelu", &floats), ("Abs", &ints), ("Shrink", &ints)] {
            let error = run_in(900, 20, op, std::slice::from_ref(x), &[], 1).unwrap_err();
            assert!(error.to_string().contains("memory"), "{op}: {error}");
            run_in(64_000, 20, op, std::slice::from_ref(x), &[], 1).unwrap();
        }
        for op in ["Sum", "Mean"] {
            needs_room_for_its_inputs(op, &[long_column(), row_of_none::<f32>()]);
        }
        // An x of no elements, with a slope of 1000.
        let none: Value = Array::new::<f32>(&[0, 1000], &[]).unwrap().into();
        let slope = value(&[0.0f32; 1000]);
        let inputs = [none, slope];
        let error = run_in(900, 16, "PRelu", &inputs, &[], 1).unwrap_err();
        assert!(error.to_string().contains("memory"), "{error}");
        let found = run_in(16_000, 16, "PRelu", &inputs, &[], 1).unwrap();
        assert_eq!(found[0].array().unwrap().shape(), [0, 1000]);
    }

    #[test]
    fn a_gate_times_its_value() {
        let (gate, by) = (value(&[1.0f32, -1.0]), value(&[2.0f32, 10.0]));
        let given = [gate.clone(), by.clone()];
        let near = |opset, op, attributes: &[Attr], expected: [f32; 2]| {
            let found = run(opset, op, &given, attributes).unwrap();
            for (a, b) in found.to_vec::<f32>().unwrap().iter().zip(expected) {
                assert!((a - b).abs() < 1e-5, "{op}: {a} {b}");
            }
        };
        near(29, "GeGLU", &[], [1.682_689_4, -1.586_552_5]);
        let tanh = [Attr::Str("approximate", "tanh")];
        near(29, "GeGLU", &tanh, [1.682_384, -1.588_08]);
        near(28, "SwiGLU", &[], [1.462_117_2, -2.689_414_2]);
        near(28, "SwiGLU", &[Attr::Float("alpha", 0.0)], [1.0, -5.0]);
        let none = Array::new::<f32>(&[0], &[]).unwrap();
        for other in ["", "Tanh", "sigmoid"] {
            let reason = format!("approximate {other:?}");
            let other = [Attr::Str("approximate", other)];
            wrong_for(&reason, 29, "GeGLU", &given, &other);
            wrong_for(
                &reason,
                29,
                "GeGLU",
                &[none.clone().into(), none.clone().into()],
                &other,
            );
        }
        for op in ["GeGLU", "SwiGLU"] {
            // One element, or one more dimension, would broadcast.
            let row = Array::new(&[1, 2], &[1.0f32, 1.0]).unwrap().into();
            for (odd, kind) in [
                (value(&[1.0f32]), "float [1]"),
                (row, "float [1, 2]"),
                (value(&[1.0f64, 1.0]), "double [2]"),
            ] {
                wrong_for(
                    &format!("inputs of float [2] and {kind}"),
                    29,
                    op,
                    &[gate.clone(), odd.clone()],
                    &[],
                );
                wrong_for(
                    &format!("inputs of {kind} and float [2]"),
                    29,
                    op,
                    &[odd, gate.clone()],
                    &[],
                );
            }
            wrong_for(
                "input 0 is of int32",
                29,
                op,
                &[value(&[1i32, 2]), value(&[1i32, 2])],
                &[],
            );
            needs_room(
                900,
                29,
                op,
                &[value(&[1.0f32; 100]), value(&[1.0f32; 100])],
                &[],
            );
        }
    }
}
