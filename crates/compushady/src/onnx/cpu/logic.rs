//! Operators of truth and of bits: comparisons, booleans, shifts, and what a float is.

use std::cmp::Ordering;

use super::{Call, spread};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, element_size};

/// Two inputs of one type, the shape they broadcast to, and where each has its elements.
struct Pair<'a> {
    a: &'a Array,
    b: &'a Array,
    shape: Vec<usize>,
    at: Vec<(usize, usize)>,
}

fn pair<'a>(call: &Call<'a>) -> Result<Pair<'a>> {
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
    let places = spread(a.shape(), &shape).into_iter();
    let at = places.zip(spread(b.shape(), &shape)).collect();
    Ok(Pair { a, b, shape, at })
}

/// Equal, Less, LessOrEqual, Greater and GreaterOrEqual. Nothing is true of a NaN.
pub(super) fn compare(call: &Call) -> Result<Vec<Value>> {
    let Pair { a, b, shape, at } = pair(call)?;
    let op = call.node.op.as_str();
    if op != "Equal" {
        call.numeric(&[a])?;
    }
    let holds = |order: Option<Ordering>| match op {
        "Equal" => order == Some(Ordering::Equal),
        "Less" => order == Some(Ordering::Less),
        "Greater" => order == Some(Ordering::Greater),
        "LessOrEqual" => order.is_some_and(Ordering::is_le),
        _ => order.is_some_and(Ordering::is_ge),
    };
    let pairs = at.into_iter();
    let made: Vec<bool> = if let (Some(a), Some(b)) = (a.strings(), b.strings()) {
        pairs.map(|(i, j)| holds(a[i].partial_cmp(&b[j]))).collect()
    } else {
        match (call.numbers(a)?, call.numbers(b)?) {
            (Numbers::Floats(a), Numbers::Floats(b)) => {
                pairs.map(|(i, j)| holds(a[i].partial_cmp(&b[j]))).collect()
            }
            (Numbers::Integers(a), Numbers::Integers(b)) => {
                pairs.map(|(i, j)| holds(a[i].partial_cmp(&b[j]))).collect()
            }
            _ => unreachable!("they are of one type"),
        }
    };
    Ok(vec![Array::new(&shape, &made)?.into()])
}

/// The elements of an input that must be of booleans.
fn booleans(call: &Call, array: &Array) -> Result<Vec<bool>> {
    if array.element_type() != ElementType::Bool {
        return Err(call.invalid(format!("an input of {}, needs bool", array.element_type())));
    }
    call.copies_fit(array, 1)?;
    array.to_vec()
}

pub(super) fn both(call: &Call) -> Result<Vec<Value>> {
    let Pair { a, b, shape, at } = pair(call)?;
    let (a, b) = (booleans(call, a)?, booleans(call, b)?);
    let pairs = at.into_iter().map(|(i, j)| (a[i], b[j]));
    let made: Vec<bool> = match call.node.op.as_str() {
        "And" => pairs.map(|(a, b)| a && b).collect(),
        "Or" => pairs.map(|(a, b)| a || b).collect(),
        _ => pairs.map(|(a, b)| a != b).collect(),
    };
    Ok(vec![Array::new(&shape, &made)?.into()])
}

pub(super) fn not(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.elements(array.shape())?;
    let made: Vec<bool> = booleans(call, array)?.into_iter().map(|v| !v).collect();
    Ok(vec![Array::new(array.shape(), &made)?.into()])
}

/// IsInf and IsNaN.
pub(super) fn is(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.elements(array.shape())?;
    let nan = call.node.op == "IsNaN";
    let negative = call.flag("detect_negative", true)?;
    let positive = call.flag("detect_positive", true)?;
    let holds = |v: f64| match nan {
        true => v.is_nan(),
        false => v == f64::INFINITY && positive || v == f64::NEG_INFINITY && negative,
    };
    let made: Vec<bool> = call.floats(0)?.into_iter().map(holds).collect();
    Ok(vec![Array::new(array.shape(), &made)?.into()])
}

/// The integers of an input of an operator of bits, which takes no others.
fn integers(call: &Call, array: &Array) -> Result<Vec<i128>> {
    call.numeric(&[array])?;
    match call.numbers(array)? {
        Numbers::Integers(v) => Ok(v),
        Numbers::Floats(_) => Err(call.invalid(format!(
            "an input of {}, needs integers",
            array.element_type()
        ))),
    }
}

/// BitwiseAnd, BitwiseOr, BitwiseXor and BitShift.
pub(super) fn bits(call: &Call) -> Result<Vec<Value>> {
    let Pair { a, b, shape, at } = pair(call)?;
    let element_type = a.element_type();
    let (a, b) = (integers(call, a)?, integers(call, b)?);
    let signed = matches!(
        element_type,
        ElementType::Int8 | ElementType::Int16 | ElementType::Int32 | ElementType::Int64
    );
    let op = call.node.op.as_str();
    let left = match op {
        "BitShift" => match call.text("direction", "")? {
            "LEFT" => true,
            "RIGHT" => false,
            other => return Err(call.invalid(format!("a direction {other:?}"))),
        },
        _ => false,
    };
    if op == "BitShift" && signed && call.node.opset < 28 {
        return Err(call.invalid(format!("an input of {element_type} before operator set 28")));
    }
    let width = 8 * element_size(element_type).expect("integers have a size") as i128;
    // By the width or more, or by less than nothing, no bit is left but copies of the sign.
    let shift = |a: i128, b: i128| match (0..width).contains(&b) {
        true if left => a << b,
        true => a >> b,
        false if !left && a < 0 => -1,
        false => 0,
    };
    let pairs = at.into_iter().map(|(i, j)| (a[i], b[j]));
    let made = pairs.map(|(a, b)| match op {
        "BitwiseAnd" => a & b,
        "BitwiseOr" => a | b,
        "BitwiseXor" => a ^ b,
        _ => shift(a, b),
    });
    let made = Numbers::Integers(made.collect());
    Ok(vec![Array::of_numbers(element_type, shape, &made)?.into()])
}

pub(super) fn bitwise_not(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    call.elements(array.shape())?;
    let made = integers(call, array)?.into_iter().map(|v| !v).collect();
    let (shape, made) = (array.shape().to_vec(), Numbers::Integers(made));
    Ok(vec![
        Array::of_numbers(array.element_type(), shape, &made)?.into(),
    ])
}

/// The same bits as another type of the same size.
pub(super) fn bit_cast(call: &Call) -> Result<Vec<Value>> {
    let array = call.array(0)?;
    let to = call.int("to", 0)?;
    if !(1..=28).contains(&to) {
        return Err(call.invalid(format!("a cast to type {to}, or no attribute to")));
    }
    let (from, to) = (array.element_type(), ElementType::from_onnx(to as i32));
    if from == to && from != ElementType::String {
        return Ok(vec![array.clone().into()]);
    }
    // Those of less than a byte have one each here: how the rest of it is filled is not said.
    let packed = |kind: ElementType| matches!(kind, ElementType::Other(21..=28));
    if packed(from) || packed(to) {
        return Err(call.unsupported(format!("elements of type {from} as {to}")));
    }
    let Some(bytes) = array
        .bytes()
        .filter(|_| element_size(from) == element_size(to))
    else {
        return Err(call.invalid(format!("{from} and {to} differ in size")));
    };
    call.elements(array.shape())?;
    let mut bytes = bytes.to_vec();
    if to == ElementType::Bool {
        // Any other byte than 0 is true, and we keep one for it.
        bytes.iter_mut().for_each(|b| *b = u8::from(*b != 0));
    }
    Ok(vec![Array::from_bytes(to, array.shape(), bytes)?.into()])
}
