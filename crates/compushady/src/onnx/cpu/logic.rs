//! Operators of truth and of bits: comparisons, booleans, shifts, and what a float is.

use std::cmp::Ordering;

use super::{Call, spread};
use crate::Result;
use crate::onnx::ElementType;
use crate::onnx::value::{Array, Numbers, Value, element_size};

/// Two inputs of one type, the shape they broadcast to, and where each has its elements in it.
struct Pair<'a> {
    a: &'a Array,
    b: &'a Array,
    shape: Vec<usize>,
    at_a: Vec<usize>,
    at_b: Vec<usize>,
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
    let (at_a, at_b) = (spread(a.shape(), &shape), spread(b.shape(), &shape));
    Ok(Pair {
        a,
        b,
        shape,
        at_a,
        at_b,
    })
}

/// Equal, Less, LessOrEqual, Greater and GreaterOrEqual. Nothing is true of a NaN.
pub(super) fn compare(call: &Call) -> Result<Vec<Value>> {
    let Pair {
        a,
        b,
        shape,
        at_a,
        at_b,
    } = pair(call)?;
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
    let pairs = at_a.into_iter().zip(at_b);
    let made: Vec<bool> = if let (Some(a), Some(b)) = (a.strings(), b.strings()) {
        let compared = |(i, j): (usize, usize)| {
            // Long ones can be broadcast to many places. 16 bytes take as long as a number.
            let (a, b): (&String, &String) = (&a[i], &b[j]);
            call.room.work(a.len().min(b.len()) / 16)?;
            Ok(holds(a.partial_cmp(b)))
        };
        pairs.map(compared).collect::<Result<_>>()?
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
    let Pair {
        a,
        b,
        shape,
        at_a,
        at_b,
    } = pair(call)?;
    let (a, b) = (booleans(call, a)?, booleans(call, b)?);
    let pairs = at_a.into_iter().zip(at_b).map(|(i, j)| (a[i], b[j]));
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
    call.numeric(&[array])?;
    call.elements(array.shape())?;
    let nan = call.node.op == "IsNaN";
    // IsNaN has no attributes: none of IsInf's is read for it.
    let (negative, positive) = match nan {
        true => (false, false),
        false => (
            call.flag("detect_negative", true)?,
            call.flag("detect_positive", true)?,
        ),
    };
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
    let Pair {
        a,
        b,
        shape,
        at_a,
        at_b,
    } = pair(call)?;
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
    let pairs = at_a.into_iter().zip(at_b).map(|(i, j)| (a[i], b[j]));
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
    if from == ElementType::String || to == ElementType::String {
        return Err(call.invalid("strings have no bits to keep"));
    }
    if from == to {
        return Ok(vec![array.clone().into()]);
    }
    // Those of less than a byte have one each here: how the rest of it is filled is not said.
    let packed = |kind: ElementType| matches!(kind, ElementType::Other(21..=23 | 25..=28));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::cpu::tests::{run, run_in, wrong};
    use crate::onnx::testing::Attr;
    use crate::onnx::value::Scalar;

    fn value<T: Scalar>(elements: &[T]) -> Value {
        Array::new(&[elements.len()], elements).unwrap().into()
    }

    fn texts(elements: &[&str]) -> Value {
        let strings = elements.iter().map(|s| s.to_string()).collect();
        Array::from_strings(&[elements.len()], strings)
            .unwrap()
            .into()
    }

    fn raw(element_type: ElementType, shape: &[usize], bytes: Vec<u8>) -> Value {
        Array::from_bytes(element_type, shape, bytes)
            .unwrap()
            .into()
    }

    /// The only output of a node of operator set 28, as the elements of `T`.
    fn made<T: Scalar>(op: &str, inputs: &[Value], attributes: &[Attr]) -> Vec<T> {
        run(28, op, inputs, attributes).unwrap().to_vec().unwrap()
    }

    const COMPARISONS: [&str; 5] = ["Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual"];

    /// What the comparisons make of two inputs, in the order of [`COMPARISONS`].
    fn compared(a: Value, b: Value) -> [Vec<bool>; 5] {
        COMPARISONS.map(|op| made(op, &[a.clone(), b.clone()], &[]))
    }

    #[test]
    fn nothing_compares_with_a_nan_and_the_zeros_are_equal() {
        let a = [f32::NAN, f32::NAN, 1.0, 0.0, -0.0];
        let b = [f32::NAN, 1.0, f32::NAN, -0.0, 0.0];
        let same = vec![false, false, false, true, true];
        let never = vec![false; 5];
        let expected = [same.clone(), never.clone(), same.clone(), never, same];
        assert_eq!(compared(value(&a), value(&b)), expected);
        let doubles = |v: [f32; 5]| value(&v.map(f64::from));
        assert_eq!(compared(doubles(a), doubles(b)), expected);
    }

    #[test]
    fn large_integers_are_not_rounded() {
        // Each pair is one number as an f64.
        let big = 1i64 << 53;
        let a = value(&[big, big + 1, -big - 1]);
        let b = value(&[big + 1, big, -big - 1]);
        let [equal, less, less_or_equal, greater, greater_or_equal] = compared(a, b);
        assert_eq!(equal, [false, false, true]);
        assert_eq!(less, [true, false, false]);
        assert_eq!(less_or_equal, [true, false, true]);
        assert_eq!(greater, [false, true, false]);
        assert_eq!(greater_or_equal, [false, true, true]);
        let inputs = [value(&[u64::MAX - 1]), value(&[u64::MAX])];
        assert_eq!(made::<bool>("Less", &inputs, &[]), [true]);
        assert_eq!(made::<bool>("Equal", &inputs, &[]), [false]);
    }

    #[test]
    fn only_equal_takes_booleans_and_strings() {
        let booleans = [value(&[true, false]), value(&[true, true])];
        assert_eq!(made::<bool>("Equal", &booleans, &[]), [true, false]);
        let strings = [texts(&["a", "b", ""]), texts(&["a", "B", ""])];
        assert_eq!(made::<bool>("Equal", &strings, &[]), [true, false, true]);
        for op in &COMPARISONS[1..] {
            assert!(wrong(28, op, &booleans, &[]).contains("bool"), "{op}");
            assert!(wrong(28, op, &strings, &[]).contains("string"), "{op}");
        }
    }

    #[test]
    fn booleans_and_no_others() {
        let a = [false, false, true, true];
        let b = [false, true, false, true];
        let inputs = [value(&a), value(&b)];
        assert_eq!(
            made::<bool>("And", &inputs, &[]),
            [false, false, false, true]
        );
        assert_eq!(made::<bool>("Or", &inputs, &[]), [false, true, true, true]);
        assert_eq!(
            made::<bool>("Xor", &inputs, &[]),
            [false, true, true, false]
        );
        assert_eq!(
            made::<bool>("Not", &[value(&a)], &[]),
            [true, true, false, false]
        );
        for input in [value(&[1u8]), value(&[1.0f32]), texts(&["true"])] {
            for op in ["And", "Or", "Xor"] {
                let inputs = [input.clone(), input.clone()];
                assert!(wrong(28, op, &inputs, &[]).contains("needs bool"), "{op}");
            }
            assert!(wrong(28, "Not", &[input], &[]).contains("needs bool"));
        }
    }

    #[test]
    fn shapes_broadcast_both_ways() {
        let column: Value = Array::new(&[3, 1], &[1i32, 2, 3]).unwrap().into();
        let row: Value = Array::new(&[1, 2], &[2i32, 3]).unwrap().into();
        let less = run(28, "Less", &[column, row], &[]).unwrap();
        assert_eq!(less.shape(), [3, 2]);
        assert_eq!(
            less.to_vec::<bool>().unwrap(),
            [true, true, false, true, false, false]
        );
        // The first input is the smaller one, then the second.
        let one: Value = Array::new(&[], &[true]).unwrap().into();
        let two = value(&[true, false]);
        for inputs in [[one.clone(), two.clone()], [two, one]] {
            assert_eq!(made::<bool>("Xor", &inputs, &[]), [false, true]);
        }
        let inputs = [value(&[1u8]), value(&[3u8, 6])];
        assert_eq!(made::<u8>("BitwiseAnd", &inputs, &[]), [1, 0]);
    }

    #[test]
    fn two_inputs_are_of_one_type() {
        let inputs = [value(&[1i32]), value(&[1i64])];
        let ops = ["And", "Or", "Xor", "BitwiseAnd", "BitwiseOr", "BitwiseXor"];
        for op in COMPARISONS.iter().chain(&ops) {
            assert!(wrong(28, op, &inputs, &[]).contains("inputs of"), "{op}");
        }
        let left = [Attr::Str("direction", "LEFT")];
        let inputs = [value(&[1u32]), value(&[1u64])];
        assert!(wrong(28, "BitShift", &inputs, &left).contains("inputs of"));
    }

    #[test]
    fn bits_of_integers() {
        let inputs = [value(&[0b1100u16]), value(&[0b1010u16])];
        assert_eq!(made::<u16>("BitwiseAnd", &inputs, &[]), [0b1000]);
        assert_eq!(made::<u16>("BitwiseOr", &inputs, &[]), [0b1110]);
        assert_eq!(made::<u16>("BitwiseXor", &inputs, &[]), [0b0110]);
        let inputs = [value(&[-1i8]), value(&[5i8])];
        assert_eq!(made::<i8>("BitwiseXor", &inputs, &[]), [-6]);
        for input in [value(&[1.0f32]), value(&[true])] {
            let inputs = [input.clone(), input.clone()];
            wrong(28, "BitwiseAnd", &inputs, &[]);
            wrong(28, "BitwiseNot", &[input], &[]);
        }
    }

    #[test]
    fn a_shift_by_the_width_or_more_leaves_no_bit() {
        let left = [Attr::Str("direction", "LEFT")];
        let right = [Attr::Str("direction", "RIGHT")];
        let inputs = [value(&[1u8, 1, 1, 1, 200]), value(&[0u8, 7, 8, 100, 1])];
        assert_eq!(made::<u8>("BitShift", &inputs, &left), [1, 128, 0, 0, 144]);
        let inputs = [value(&[128u8, 128, 128]), value(&[7u8, 8, 255])];
        assert_eq!(made::<u8>("BitShift", &inputs, &right), [1, 0, 0]);
        let inputs = [value(&[1u64, 1]), value(&[63u64, 64])];
        assert_eq!(made::<u64>("BitShift", &inputs, &left), [1 << 63, 0]);
        let inputs = [value(&[u64::MAX]), value(&[u64::MAX])];
        assert_eq!(made::<u64>("BitShift", &inputs, &left), [0]);

        // By a negative number too, and a negative number to the right keeps its sign.
        let a = value(&[-8i8, -8, -8, -8, 8, 8]);
        let b = value(&[1i8, 8, -1, 100, -1, 8]);
        assert_eq!(
            made::<i8>("BitShift", &[a, b], &right),
            [-4, -1, -1, -1, 0, 0]
        );
        let inputs = [value(&[-8i8, -8, -8, 1]), value(&[1i8, 8, -1, 7])];
        assert_eq!(made::<i8>("BitShift", &inputs, &left), [-16, 0, 0, -128]);
        let inputs = [value(&[i64::MIN, -1]), value(&[63i64, 64])];
        assert_eq!(made::<i64>("BitShift", &inputs, &right), [-1, -1]);
    }

    #[test]
    fn a_shift_that_is_an_error() {
        let left = [Attr::Str("direction", "LEFT")];
        let signed = [
            value(&[1i8]),
            value(&[1i16]),
            value(&[1i32]),
            value(&[1i64]),
        ];
        for one in signed {
            let inputs = [one.clone(), one];
            assert!(wrong(27, "BitShift", &inputs, &left).contains("operator set 28"));
        }
        // Unsigned ones are older.
        let inputs = [value(&[1u32]), value(&[1u32])];
        let shifted = run(11, "BitShift", &inputs, &left).unwrap();
        assert_eq!(shifted.to_vec::<u32>().unwrap(), [2]);
        for attributes in [&[Attr::Str("direction", "UP")][..], &[]] {
            assert!(wrong(28, "BitShift", &inputs, attributes).contains("direction"));
        }
        let inputs = [value(&[1.0f32]), value(&[1.0f32])];
        assert!(wrong(28, "BitShift", &inputs, &left).contains("integers"));
    }

    #[test]
    fn not_of_an_unsigned_zero_is_the_largest() {
        let not = |input| run(28, "BitwiseNot", &[input], &[]).unwrap();
        assert_eq!(not(value(&[0u8])).to_vec::<u8>().unwrap(), [u8::MAX]);
        assert_eq!(not(value(&[0u16])).to_vec::<u16>().unwrap(), [u16::MAX]);
        assert_eq!(not(value(&[0u32])).to_vec::<u32>().unwrap(), [u32::MAX]);
        assert_eq!(not(value(&[0u64])).to_vec::<u64>().unwrap(), [u64::MAX]);
        let signed = not(value(&[0i32, 5, i32::MIN]));
        assert_eq!(signed.to_vec::<i32>().unwrap(), [-1, -6, i32::MAX]);
    }

    #[test]
    fn a_bit_cast_keeps_every_bit() {
        let to = |number| [Attr::Int("to", number)];
        // A quiet NaN with a payload, a signalling one, -0.
        let bits = [0x7fc0_1234u32, 0x7f80_0001, 0x8000_0000];
        let floats = value(&bits.map(f32::from_bits));
        let ints = run(28, "BitCast", &[floats], &to(12)).unwrap();
        assert_eq!(ints.to_vec::<u32>().unwrap(), bits);
        let back = run(28, "BitCast", &[ints.into()], &to(1)).unwrap();
        let back = back.to_vec::<f32>().unwrap();
        assert_eq!(back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);

        let bytes = value(&[0u8, 1, 2, 255]);
        let truths = run(28, "BitCast", &[bytes], &to(9)).unwrap();
        assert_eq!(truths.bytes().unwrap(), [0, 1, 1, 1]);
        let back = run(28, "BitCast", &[truths.into()], &to(3)).unwrap();
        assert_eq!(back.to_vec::<i8>().unwrap(), [0, 1, 1, 1]);
        // FLOAT8E8M0, a type of a whole byte between those of less.
        let kept = run(28, "BitCast", &[value(&[200u8])], &to(24)).unwrap();
        assert_eq!(kept.element_type(), ElementType::Other(24));
        assert_eq!(kept.bytes().unwrap(), [200]);
    }

    #[test]
    fn a_bit_cast_that_is_an_error() {
        let to = |number| [Attr::Int("to", number)];
        let float = value(&[1.0f32]);
        // int64, int16.
        for number in [7, 5] {
            let what = wrong(28, "BitCast", std::slice::from_ref(&float), &to(number));
            assert!(what.contains("differ in size"), "{what}");
        }
        let text = texts(&["a"]);
        for (input, number) in [(&text, 3), (&text, 8), (&value(&[1u8]), 8)] {
            let what = wrong(28, "BitCast", std::slice::from_ref(input), &to(number));
            assert!(what.contains("strings"), "{what}");
        }
        for number in [0, 29] {
            wrong(28, "BitCast", std::slice::from_ref(&float), &to(number));
        }
        wrong(28, "BitCast", &[float], &[]);
        // Elements of 4 and of 2 bits, to them and from them.
        for number in [21, 22, 23, 25, 26] {
            let made = run(28, "BitCast", &[value(&[1u8])], &to(number));
            assert!(matches!(made, Err(Error::Unsupported(_))), "{number}");
            let packed = raw(ElementType::Other(number as i32), &[1], vec![1]);
            let made = run(28, "BitCast", &[packed], &to(2));
            assert!(matches!(made, Err(Error::Unsupported(_))), "{number}");
        }
    }

    #[test]
    fn infinities_of_the_signs_asked_for() {
        let halves = [0x7c00u16, 0xfc00, 0x7e00, 0x3c00, 0x8000];
        let bytes = halves.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0, -0.0];
        let inputs = [
            value(&x),
            value(&x.map(f64::from)),
            raw(ElementType::Float16, &[5], bytes),
        ];
        for input in inputs {
            let is = |op, attributes: &[Attr]| {
                made::<bool>(op, std::slice::from_ref(&input), attributes)
            };
            assert_eq!(is("IsInf", &[]), [true, true, false, false, false]);
            let positive = [Attr::Int("detect_negative", 0)];
            assert_eq!(is("IsInf", &positive), [true, false, false, false, false]);
            let negative = [Attr::Int("detect_positive", 0)];
            assert_eq!(is("IsInf", &negative), [false, true, false, false, false]);
            let neither = [
                Attr::Int("detect_negative", 0),
                Attr::Int("detect_positive", 0),
            ];
            assert_eq!(is("IsInf", &neither), [false; 5]);
            assert_eq!(is("IsNaN", &[]), [false, false, true, false, false]);
            let stray = [Attr::Int("detect_negative", 2)];
            assert_eq!(is("IsNaN", &stray), [false, false, true, false, false]);
        }
        for op in ["IsInf", "IsNaN"] {
            assert!(wrong(28, op, &[value(&[1i32])], &[]).contains("floats"));
            assert!(wrong(28, op, &[texts(&["inf"])], &[]).contains("string"));
            wrong(28, op, &[value(&[true])], &[]);
        }
    }

    #[test]
    fn booleans_and_bits_need_room() {
        let truths = value(&[true; 100]);
        let floats = value(&[1.0f32; 100]);
        let ints = value(&[1i32; 100]);
        let to = [Attr::Int("to", 12)];
        let two = |v: &Value| vec![v.clone(), v.clone()];
        for (op, inputs, attributes) in [
            ("And", two(&truths), &[][..]),
            ("BitwiseAnd", two(&ints), &[]),
            ("IsNaN", vec![floats.clone()], &[]),
            ("Not", vec![truths.clone()], &[]),
            ("BitCast", vec![floats.clone()], &to),
        ] {
            run_in(1 << 20, 28, op, &inputs, attributes, 1).unwrap();
            match run_in(100, 28, op, &inputs, attributes, 1) {
                // The kernel's own refusal, not one of the runner about what was made.
                Err(Error::Unsupported(what)) => {
                    assert!(what.contains("this run may take"), "{op}: {what}")
                }
                other => panic!("{op}: {other:?}"),
            }
        }
    }

    #[test]
    fn cast_like_reads_the_type_alone() {
        let x = value(&[1.7f32, -1.7, 0.0]);
        let like = value::<i32>(&[]);
        let cast = made::<i32>("CastLike", &[x.clone(), like], &[]);
        assert_eq!(cast, [1, -1, 0]);
        // Of another shape, whose elements are not what is asked for.
        let like: Value = Array::new(&[2, 1], &[true, true]).unwrap().into();
        let cast = run(28, "CastLike", &[x, like], &[]).unwrap();
        assert_eq!(cast.shape(), [3]);
        assert_eq!(cast.to_vec::<bool>().unwrap(), [true, true, false]);
    }

    #[test]
    fn size_counts_the_elements() {
        let size = |input: Value| {
            let size = run(28, "Size", &[input], &[]).unwrap();
            assert!(size.shape().is_empty());
            size.to_vec::<i64>().unwrap()[0]
        };
        let zeros = vec![0; 24];
        assert_eq!(size(raw(ElementType::Int8, &[2, 3, 4], zeros)), 24);
        assert_eq!(size(Array::new(&[], &[7.0f32]).unwrap().into()), 1);
        assert_eq!(size(texts(&["a", "b"])), 2);
        let huge = 1 << (usize::BITS - 2);
        assert_eq!(
            size(raw(ElementType::Float32, &[huge, huge, 0], Vec::new())),
            0
        );
    }
}
