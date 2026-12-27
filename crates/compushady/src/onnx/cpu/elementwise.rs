//! Operators that compute each element from those at the same place.

use super::{Call, spread};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value};

/// `count` numbers of `from`, broadcast.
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

pub(super) fn arithmetic(call: &Call) -> Result<Vec<Value>> {
    let arrays = call.arrays()?;
    let op = call.node.op.as_str();
    if !matches!(op, "Max" | "Min") && arrays.len() != 2 {
        return Err(call.invalid(format!("{} inputs, takes 2", arrays.len())));
    }
    let element_type = arrays[0].element_type();
    // Only a Pow may have an exponent of another type.
    let odd = arrays.iter().find(|a| a.element_type() != element_type);
    if element_type == ElementType::Bool || (op != "Pow" && odd.is_some()) {
        let types: Vec<_> = arrays
            .iter()
            .map(|a| a.element_type().to_string())
            .collect();
        return Err(call.invalid(format!("inputs of {types:?}")));
    }
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let shape = call.broadcast(&shapes)?;
    call.elements(&shape)?;
    let truncated = call.int("fmod", 0)? != 0;
    let mut total = spread_numbers(arrays[0].numbers()?, shapes[0], &shape);
    for array in &arrays[1..] {
        let next = spread_numbers(array.numbers()?, array.shape(), &shape);
        total = match (total, next) {
            (Numbers::Floats(a), b) => {
                let b = match b {
                    Numbers::Floats(b) => b,
                    Numbers::Integers(b) => b.into_iter().map(|b| b as f64).collect(),
                };
                let f = |a: f64, b: f64| match op {
                    "Add" => a + b,
                    "Sub" => a - b,
                    "Mul" => a * b,
                    "Div" => a / b,
                    "Pow" => a.powf(b),
                    "Mod" if truncated => a % b,
                    // The sign of the divisor, as Python's.
                    "Mod" => {
                        let rest = a % b;
                        if rest != 0.0 && (rest < 0.0) != (b < 0.0) {
                            rest + b
                        } else {
                            rest
                        }
                    }
                    // A NaN stays one.
                    _ if a.is_nan() || b.is_nan() => f64::NAN,
                    "Max" => a.max(b),
                    _ => a.min(b),
                };
                Numbers::Floats(a.into_iter().zip(b).map(|(a, b)| f(a, b)).collect())
            }
            // Of an integer to a power that is a float.
            (Numbers::Integers(a), Numbers::Floats(b)) => Numbers::Floats(
                a.into_iter()
                    .zip(b)
                    .map(|(a, b)| (a as f64).powf(b))
                    .collect(),
            ),
            (Numbers::Integers(a), Numbers::Integers(b)) => {
                if matches!(op, "Div" | "Mod") && b.contains(&0) {
                    return Err(call.invalid("an integer divided by 0"));
                }
                let f = |a: i128, b: i128| match op {
                    "Add" => a + b,
                    "Sub" => a - b,
                    // Two uint64 do not fit; the low bits are right.
                    "Mul" => a.wrapping_mul(b),
                    "Div" => a / b,
                    "Pow" => power(a, b),
                    "Mod" if truncated => a % b,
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
                };
                Numbers::Integers(a.into_iter().zip(b).map(|(a, b)| f(a, b)).collect())
            }
        };
    }
    Ok(vec![Array::of_numbers(element_type, shape, &total)?.into()])
}

pub(super) fn equal(call: &Call) -> Result<Vec<Value>> {
    let (a, b) = (call.array(0)?, call.array(1)?);
    if a.element_type() != b.element_type() {
        return Err(call.invalid(format!(
            "inputs of {} and {}",
            a.element_type(),
            b.element_type()
        )));
    }
    let shape = call.broadcast(&[a.shape(), b.shape()])?;
    call.elements(&shape)?;
    let (at_a, at_b) = (spread(a.shape(), &shape), spread(b.shape(), &shape));
    let pairs = at_a.into_iter().zip(at_b);
    let same: Vec<bool> = if let (Some(a), Some(b)) = (a.strings(), b.strings()) {
        pairs.map(|(i, j)| a[i] == b[j]).collect()
    } else {
        match (a.numbers()?, b.numbers()?) {
            (Numbers::Floats(a), Numbers::Floats(b)) => pairs.map(|(i, j)| a[i] == b[j]).collect(),
            (Numbers::Integers(a), Numbers::Integers(b)) => {
                pairs.map(|(i, j)| a[i] == b[j]).collect()
            }
            _ => unreachable!("they are of one type"),
        }
    };
    Ok(vec![Array::new(&shape, &same)?.into()])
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
    let condition = condition.to_vec::<bool>()?;
    // Both in one tensor: the second comes after the first.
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
    Ok(vec![both.take(shape, &offsets, None).into()])
}

pub(super) fn clip(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.elements(array.shape())?;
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
        Ok(Some(bound.numbers()?))
    };
    let (low, high) = if call.node.opset < 11 {
        let given = |name, default| Ok(Some(Numbers::Floats(vec![call.float(name, default)?])));
        (given("min", f32::MIN)?, given("max", f32::MAX)?)
    } else {
        (bound(1)?, bound(2)?)
    };
    let clipped = match array.numbers()? {
        Numbers::Floats(mut v) => {
            for value in &mut v {
                // A NaN stays one, and the upper bound wins over the lower one.
                if let Some(Numbers::Floats(low)) = &low
                    && *value < low[0]
                {
                    *value = low[0];
                }
                if let Some(Numbers::Floats(high)) = &high
                    && *value > high[0]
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
    let array = call.array(0)?;
    let to = ElementType::from_onnx(call.int("to", 0)? as i32);
    if to == ElementType::Other(0) {
        return Err(call.invalid("no attribute to"));
    }
    if to == array.element_type() {
        return Ok(vec![array.clone().into()]);
    }
    call.elements(array.shape())?;
    Ok(vec![
        Array::of_numbers(to, array.shape().to_vec(), &array.numbers()?)?.into(),
    ])
}

/// The error function, to about the last digit of a f64 that a f32 can see.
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

pub(super) fn unary(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.elements(array.shape())?;
    // Relu alone takes integers, since operator set 14.
    if let ("Relu", Numbers::Integers(v)) = (call.node.op.as_str(), array.numbers()?) {
        let v = Numbers::Integers(v.into_iter().map(|v| v.max(0)).collect());
        return Ok(vec![
            Array::of_numbers(array.element_type(), array.shape().to_vec(), &v)?.into(),
        ]);
    }
    let floats = call.floats(0)?;
    let hard = call.node.op == "HardSigmoid";
    let alpha = call.float("alpha", if hard { 0.2 } else { 0.01 })?;
    let beta = call.float("beta", 0.5)?;
    let f = |x: f64| match call.node.op.as_str() {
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
        "Tanh" => x.tanh(),
        "Sqrt" => x.sqrt(),
        "Exp" => x.exp(),
        "Log" => x.ln(),
        "Erf" => erf(x),
        "Reciprocal" => 1.0 / x,
        // Without an overflow of the exponential.
        _ => x.max(0.0) + (-x.abs()).exp().ln_1p(),
    };
    call.result(
        array,
        array.shape().to_vec(),
        floats.into_iter().map(f).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
