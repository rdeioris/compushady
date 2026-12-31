//! The values a `Runner` takes, computes and returns: tensors of any type, sequences, optionals.

use std::sync::Arc;

use super::ElementType;
use crate::{Error, Result};

/// What an input, an output or anything between them can be in ONNX.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    Array(Array),
    /// Values in order. This form is provisional: an empty sequence has no element type yet.
    Sequence(Vec<Value>),
    /// An optional value that is not there. One that is there is the value itself.
    Nothing,
}

impl From<Array> for Value {
    fn from(array: Array) -> Value {
        Value::Array(array)
    }
}

impl Value {
    /// The tensor this is, if it is one.
    pub fn array(&self) -> Option<&Array> {
        match self {
            Value::Array(array) => Some(array),
            _ => None,
        }
    }

    /// The memory it holds.
    pub(crate) fn bytes(&self) -> u64 {
        match self {
            Value::Array(array) => match &*array.data {
                Data::Bytes(bytes) => bytes.len() as u64,
                Data::Strings(strings) => strings.iter().map(|s| s.len() as u64 + 24).sum(),
            },
            Value::Sequence(values) => values.iter().map(Value::bytes_in_sequence).sum(),
            Value::Nothing => 0,
        }
    }

    /// The memory it takes in a sequence, which can have very many values of few elements or none.
    pub(crate) fn bytes_in_sequence(&self) -> u64 {
        // The counts of the `Arc`, `Data` itself, and what an allocator rounds up.
        const HEADER: u64 = 64;
        self.own_bytes() + self.bytes() + self.array().map_or(0, |_| HEADER)
    }

    /// The memory of a copy, which shares the elements of tensors. Only a sequence can be long.
    pub(crate) fn bytes_of_copy(&self) -> u64 {
        match self {
            Value::Sequence(values) => {
                let copies = values.iter().map(|v| v.own_bytes() + v.bytes_of_copy());
                copies.sum()
            }
            _ => 0,
        }
    }

    /// Of the value alone, with its shape.
    fn own_bytes(&self) -> u64 {
        let shape = self.array().map_or(0, |array| size_of_val(array.shape()));
        (size_of::<Value>() + shape) as u64
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Data {
    /// The elements in ONNX order, little endian. Those of less than a byte have a byte each.
    Bytes(Vec<u8>),
    Strings(Vec<String>),
}

/// A tensor in the memory of the CPU, of any of ONNX's element types. A clone shares the elements.
///
/// Two are equal when their types, their shapes and the bytes of their elements are: a NaN equals
/// the same NaN, and 0.0 differs from -0.0.
#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    element_type: ElementType,
    shape: Vec<usize>,
    data: Arc<Data>,
}

mod sealed {
    pub trait Sealed {}
}

/// The Rust types that elements of an [`Array`] can be read and given as.
pub trait Scalar: Copy + sealed::Sealed {
    const TYPE: ElementType;
    #[doc(hidden)]
    fn write(self, into: &mut Vec<u8>);
    #[doc(hidden)]
    fn read(bytes: &[u8]) -> Self;
}

macro_rules! scalars {
    ($($rust:ty => $type:ident),*) => { $(
        impl sealed::Sealed for $rust {}
        impl Scalar for $rust {
            const TYPE: ElementType = ElementType::$type;
            fn write(self, into: &mut Vec<u8>) {
                into.extend_from_slice(&self.to_le_bytes());
            }
            fn read(bytes: &[u8]) -> Self {
                Self::from_le_bytes(bytes.try_into().expect("chunks of the element's size"))
            }
        }
    )* };
}
scalars!(f32 => Float32, f64 => Float64, i8 => Int8, i16 => Int16, i32 => Int32, i64 => Int64,
    u8 => Uint8, u16 => Uint16, u32 => Uint32, u64 => Uint64);

impl sealed::Sealed for bool {}
impl Scalar for bool {
    const TYPE: ElementType = ElementType::Bool;
    fn write(self, into: &mut Vec<u8>) {
        into.push(self.into());
    }
    fn read(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
}

/// The bytes of one element; `None` for strings and types ONNX does not have.
pub(crate) fn element_size(element_type: ElementType) -> Option<usize> {
    Some(match element_type {
        ElementType::Bool | ElementType::Int8 | ElementType::Uint8 => 1,
        ElementType::Float16 | ElementType::BFloat16 | ElementType::Int16 | ElementType::Uint16 => {
            2
        }
        ElementType::Float32 | ElementType::Int32 | ElementType::Uint32 => 4,
        ElementType::Float64 | ElementType::Int64 | ElementType::Uint64 => 8,
        // complex64 and complex128.
        ElementType::Other(14) => 8,
        ElementType::Other(15) => 16,
        // The float8 kinds, and the integers and floats of 6, 4 and 2 bits, a byte each.
        ElementType::Other(17..=28) => 1,
        ElementType::Other(_) | ElementType::String => return None,
    })
}

/// The number of elements, if it fits.
pub(crate) fn count(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
}

/// ONNX's sizes are int64: no dimension is larger.
fn check_sizes(shape: &[usize]) -> Result<()> {
    if shape.iter().any(|d| *d as u64 > i64::MAX as u64) {
        return Err(Error::Value(format!(
            "ONNX tensor {shape:?}: a dimension is beyond int64"
        )));
    }
    Ok(())
}

/// An integer as an f64 that rounds to any shorter float as the integer itself would: of the two
/// f64 around one that is not exact, the odd one.
fn to_odd(value: i128) -> f64 {
    let near = value as f64;
    let beyond = value - near as i128;
    if beyond == 0 || near.to_bits() & 1 == 1 {
        return near;
    }
    // One step towards the integer: away from 0 if it is farther from 0.
    let bits = near.to_bits();
    f64::from_bits(if (beyond > 0) == (value > 0) {
        bits + 1
    } else {
        bits - 1
    })
}

/// The numbers of an array as the CPU kernels compute with them: floats of any size as f64, and
/// integers of any size, and booleans, as i128.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Numbers {
    Floats(Vec<f64>),
    Integers(Vec<i128>),
}

/// A float with `mantissa` explicit bits and an exponent of `exponent` bits, as IEEE lays it out.
fn encode(value: f64, exponent: u32, mantissa: u32) -> u16 {
    let sign = u16::from(value.is_sign_negative()) << (exponent + mantissa);
    let largest = (1u16 << exponent) - 1;
    if value.is_nan() {
        return sign | largest << mantissa | 1 << (mantissa - 1);
    }
    let bias = i32::from(largest >> 1);
    let value = value.abs();
    if value == 0.0 {
        return sign;
    }
    if value.is_infinite() {
        return sign | largest << mantissa;
    }
    // The exponent of the value, or that of the subnormals.
    let power = ((value.to_bits() >> 52) as i32 - 1023).max(1 - bias);
    // In units of the last place; a multiplication by a power of two is exact here.
    let units = value * 2f64.powi(mantissa as i32 - power);
    let rounded = units.round_ties_even() as u32;
    // The implicit bit of a normal number adds one to the exponent, as does a carry.
    let bits = ((power + bias - 1) as u32) * (1 << mantissa) + rounded;
    sign | bits.min(u32::from(largest) << mantissa) as u16
}

fn decode(bits: u16, exponent: u32, mantissa: u32) -> f64 {
    let sign = if bits >> (exponent + mantissa) != 0 {
        -1.0
    } else {
        1.0
    };
    let largest = (1i32 << exponent) - 1;
    let power = i32::from(bits >> mantissa) & largest;
    let fraction = f64::from(bits & ((1 << mantissa) - 1));
    let bias = largest >> 1;
    let unit = 2f64.powi(1 - bias - mantissa as i32);
    sign * match power {
        0 => fraction * unit,
        _ if power == largest => {
            if fraction == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (fraction + f64::from(1u32 << mantissa)) * unit * 2f64.powi(power - 1),
    }
}

impl Array {
    /// A tensor of these elements, in ONNX order.
    pub fn new<T: Scalar>(shape: &[usize], elements: &[T]) -> Result<Array> {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(elements));
        for element in elements {
            element.write(&mut bytes);
        }
        Array::from_bytes(T::TYPE, shape, bytes)
    }

    /// A tensor of any type but strings: `bytes` are its elements in ONNX order, little endian.
    /// Those of 2 and 4 bits have a byte each. An [`ElementType::Other`] of a type that has a
    /// variant is that variant.
    pub fn from_bytes(element_type: ElementType, shape: &[usize], bytes: Vec<u8>) -> Result<Array> {
        let element_type = match element_type {
            ElementType::Other(number) => ElementType::from_onnx(number),
            known => known,
        };
        check_sizes(shape)?;
        let size = element_size(element_type).ok_or_else(|| {
            Error::Value(format!("ONNX elements of {element_type} are not bytes"))
        })?;
        if count(shape).and_then(|n| n.checked_mul(size)) != Some(bytes.len()) {
            return Err(Error::Value(format!(
                "ONNX tensor of {element_type} {shape:?} from {} bytes",
                bytes.len()
            )));
        }
        Ok(Array {
            element_type,
            shape: shape.to_vec(),
            data: Arc::new(Data::Bytes(bytes)),
        })
    }

    /// A tensor of strings.
    pub fn from_strings(shape: &[usize], strings: Vec<String>) -> Result<Array> {
        check_sizes(shape)?;
        if count(shape) != Some(strings.len()) {
            return Err(Error::Value(format!(
                "ONNX tensor {shape:?} from {} strings",
                strings.len()
            )));
        }
        Ok(Array {
            element_type: ElementType::String,
            shape: shape.to_vec(),
            data: Arc::new(Data::Strings(strings)),
        })
    }

    pub fn element_type(&self) -> ElementType {
        self.element_type
    }

    /// The dimensions in ONNX order, none for a scalar.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The elements, which must be of the type asked for: nothing is converted.
    pub fn to_vec<T: Scalar>(&self) -> Result<Vec<T>> {
        match &*self.data {
            Data::Bytes(bytes) if self.element_type == T::TYPE => Ok(bytes
                .chunks(std::mem::size_of::<T>())
                .map(T::read)
                .collect()),
            _ => Err(Error::Value(format!(
                "ONNX tensor of {} read as {}",
                self.element_type,
                T::TYPE
            ))),
        }
    }

    /// The elements as [`from_bytes`](Self::from_bytes) takes them; `None` for strings.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &*self.data {
            Data::Bytes(bytes) => Some(bytes),
            Data::Strings(_) => None,
        }
    }

    /// The elements of a tensor of strings.
    pub fn strings(&self) -> Option<&[String]> {
        match &*self.data {
            Data::Strings(strings) => Some(strings),
            Data::Bytes(_) => None,
        }
    }

    /// What its elements have allocated beyond their number.
    #[cfg(test)]
    pub(crate) fn spare(&self) -> usize {
        match &*self.data {
            Data::Bytes(bytes) => bytes.capacity() - bytes.len(),
            Data::Strings(strings) => strings.capacity() - strings.len(),
        }
    }

    /// How many elements it has.
    pub(crate) fn len(&self) -> usize {
        count(&self.shape).expect("the elements are in memory")
    }

    /// The same elements in another shape of as many.
    pub(crate) fn reshaped(&self, shape: Vec<usize>) -> Array {
        debug_assert_eq!(count(&shape), Some(self.len()));
        Array {
            shape,
            ..self.clone()
        }
    }

    /// The elements at `offsets`, in that order. `usize::MAX` is the element of `fill`, or without
    /// one a 0 or an empty string.
    pub(crate) fn take(&self, shape: Vec<usize>, offsets: &[usize], fill: Option<&Array>) -> Array {
        debug_assert_eq!(count(&shape), Some(offsets.len()));
        let data = match &*self.data {
            Data::Strings(from) => Data::Strings(
                offsets
                    .iter()
                    .map(|at| match *at {
                        usize::MAX => fill
                            .and_then(Array::strings)
                            .map_or_else(String::new, |fill| fill[0].clone()),
                        at => from[at].clone(),
                    })
                    .collect(),
            ),
            Data::Bytes(from) => {
                let size = element_size(self.element_type).expect("bytes have a size");
                let zero = [0; 16];
                let fill = fill.and_then(Array::bytes).unwrap_or(&zero[..size]);
                let mut bytes = Vec::with_capacity(offsets.len() * size);
                for at in offsets {
                    bytes.extend_from_slice(match *at {
                        usize::MAX => fill,
                        at => &from[at * size..][..size],
                    });
                }
                Data::Bytes(bytes)
            }
        };
        Array {
            element_type: self.element_type,
            shape,
            data: Arc::new(data),
        }
    }

    pub(crate) fn numbers(&self) -> Result<Numbers> {
        fn floats<T: Scalar + Into<f64>>(array: &Array) -> Result<Numbers> {
            Ok(Numbers::Floats(
                array.to_vec::<T>()?.into_iter().map(T::into).collect(),
            ))
        }
        fn integers<T: Scalar + Into<i128>>(array: &Array) -> Result<Numbers> {
            Ok(Numbers::Integers(
                array.to_vec::<T>()?.into_iter().map(T::into).collect(),
            ))
        }
        let halves = |exponent, mantissa| {
            let bytes = self.bytes().unwrap_or_default().as_chunks::<2>().0.iter();
            Ok(Numbers::Floats(
                bytes
                    .map(|b| decode(u16::from_le_bytes(*b), exponent, mantissa))
                    .collect(),
            ))
        };
        match self.element_type {
            ElementType::Float32 => floats::<f32>(self),
            ElementType::Float64 => floats::<f64>(self),
            ElementType::Float16 => halves(5, 10),
            ElementType::BFloat16 => halves(8, 7),
            ElementType::Int8 => integers::<i8>(self),
            ElementType::Int16 => integers::<i16>(self),
            ElementType::Int32 => integers::<i32>(self),
            ElementType::Int64 => integers::<i64>(self),
            ElementType::Uint8 => integers::<u8>(self),
            ElementType::Uint16 => integers::<u16>(self),
            ElementType::Uint32 => integers::<u32>(self),
            ElementType::Uint64 => integers::<u64>(self),
            ElementType::Bool => integers::<bool>(self),
            other => Err(Error::Unsupported(format!(
                "computing with ONNX elements of {other}"
            ))),
        }
    }

    /// These numbers in a tensor of `element_type`. Floats are rounded to the nearest one, and
    /// integers wrap around. Between the two kinds, a float loses its fraction and stops at the
    /// ends of the range (a NaN is 0), and anything but 0 is true.
    pub(crate) fn of_numbers(
        element_type: ElementType,
        shape: Vec<usize>,
        numbers: &Numbers,
    ) -> Result<Array> {
        let count = match numbers {
            Numbers::Floats(v) => v.len(),
            Numbers::Integers(v) => v.len(),
        };
        // Exactly: the memory of a run is counted by the length.
        let mut bytes = Vec::with_capacity(count * element_size(element_type).unwrap_or(0));
        macro_rules! integers {
            ($type:ty) => {
                match numbers {
                    Numbers::Floats(v) => v.iter().for_each(|v| (*v as $type).write(&mut bytes)),
                    Numbers::Integers(v) => v.iter().for_each(|v| (*v as $type).write(&mut bytes)),
                }
            };
        }
        let mut floats = |write: &dyn Fn(f64, &mut Vec<u8>)| match numbers {
            Numbers::Floats(v) => v.iter().for_each(|v| write(*v, &mut bytes)),
            Numbers::Integers(v) => v.iter().for_each(|v| write(to_odd(*v), &mut bytes)),
        };
        match element_type {
            ElementType::Float32 => floats(&|v, bytes| (v as f32).write(bytes)),
            // Rounded to the nearest one, not to the odd one.
            ElementType::Float64 => match numbers {
                Numbers::Floats(v) => v.iter().for_each(|v| v.write(&mut bytes)),
                Numbers::Integers(v) => v.iter().for_each(|v| (*v as f64).write(&mut bytes)),
            },
            ElementType::Float16 => floats(&|v, bytes| encode(v, 5, 10).write(bytes)),
            ElementType::BFloat16 => floats(&|v, bytes| encode(v, 8, 7).write(bytes)),
            ElementType::Int8 => integers!(i8),
            ElementType::Int16 => integers!(i16),
            ElementType::Int32 => integers!(i32),
            ElementType::Int64 => integers!(i64),
            ElementType::Uint8 => integers!(u8),
            ElementType::Uint16 => integers!(u16),
            ElementType::Uint32 => integers!(u32),
            ElementType::Uint64 => integers!(u64),
            ElementType::Bool => match numbers {
                Numbers::Floats(v) => bytes.extend(v.iter().map(|v| u8::from(*v != 0.0))),
                Numbers::Integers(v) => bytes.extend(v.iter().map(|v| u8::from(*v != 0))),
            },
            other => {
                return Err(Error::Unsupported(format!(
                    "computing ONNX elements of {other}"
                )));
            }
        }
        Array::from_bytes(element_type, &shape, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_come_back() {
        // Every finite float16 and bfloat16, infinities included.
        for (exponent, mantissa) in [(5, 10), (8, 7)] {
            for bits in 0..=u16::MAX {
                let value = decode(bits, exponent, mantissa);
                if !value.is_nan() {
                    assert_eq!(encode(value, exponent, mantissa), bits, "{value}");
                }
            }
            assert!(decode(encode(f64::NAN, exponent, mantissa), exponent, mantissa).is_nan());
        }
    }

    #[test]
    fn half_floats_round_to_even() {
        let half = |v| encode(v, 5, 10);
        assert_eq!(half(1.0 + 1.0 / 2048.0), half(1.0));
        assert_eq!(half(1.0 + 3.0 / 2048.0), half(1.0 + 2.0 / 1024.0));
        // The largest one, the first value that rounds to infinity, the smallest subnormal.
        assert_eq!(
            [half(65504.0), half(65519.9), half(65520.0)],
            [0x7bff, 0x7bff, 0x7c00]
        );
        assert_eq!(
            [half(2f64.powi(-24)), half(2f64.powi(-25)), half(-1e-30)],
            [1, 0, 0x8000]
        );
    }

    #[test]
    fn numbers_of_another_type() {
        let ints = Numbers::Integers(vec![-1, 300]);
        let bytes = |t, n: &Numbers| {
            Array::of_numbers(t, vec![2], n)
                .unwrap()
                .bytes()
                .unwrap()
                .to_vec()
        };
        assert_eq!(bytes(ElementType::Uint8, &ints), [255, 44]);
        assert_eq!(bytes(ElementType::Bool, &ints), [1, 1]);
        let floats = Numbers::Floats(vec![-1.9, f64::INFINITY]);
        assert_eq!(bytes(ElementType::Int8, &floats), [255, 127]);
    }

    #[test]
    fn wrong_sizes_and_types_are_errors() {
        assert!(Array::new(&[2, 2], &[1f32; 3]).is_err());
        assert!(Array::from_bytes(ElementType::String, &[0], vec![]).is_err());
        // Sizes that wrap in 64 bits.
        assert!(Array::from_bytes(ElementType::Int8, &[1 << 33, 1 << 33], vec![]).is_err());
        assert!(Array::new(&[1], &[1i32]).unwrap().to_vec::<f32>().is_err());
        assert_eq!(Array::new(&[0, 5], &[0i64; 0]).unwrap().len(), 0);
    }

    #[test]
    fn a_number_of_a_type_with_a_variant_is_that_type() {
        let bytes = 1f32.to_le_bytes().to_vec();
        let made = Array::from_bytes(ElementType::Other(1), &[1], bytes).unwrap();
        assert_eq!(made.element_type(), ElementType::Float32);
        assert_eq!(made.to_vec::<f32>().unwrap(), [1.0]);
        // Strings are no bytes, and a type without a variant stays a number.
        assert!(Array::from_bytes(ElementType::Other(8), &[0], vec![]).is_err());
        let made = Array::from_bytes(ElementType::Other(17), &[1], vec![0]).unwrap();
        assert_eq!(made.element_type(), ElementType::Other(17));
    }

    #[test]
    fn numbers_take_no_more_than_their_bytes() {
        let numbers = Numbers::Floats(vec![0.0; 1000]);
        for element_type in [ElementType::Float32, ElementType::Int64, ElementType::Bool] {
            let made = Array::of_numbers(element_type, vec![1000], &numbers).unwrap();
            assert!(made.spare() < 8, "{element_type}: {}", made.spare());
        }
    }

    #[test]
    fn a_dimension_beyond_int64_is_an_error() {
        let shape = [0, usize::MAX];
        assert!(Array::from_bytes(ElementType::Int8, &shape, vec![]).is_err());
        assert!(Array::from_strings(&shape, vec![]).is_err());
        let huge = [isize::MAX as usize, isize::MAX as usize, 0];
        assert_eq!(Array::new(&huge, &[0u8; 0]).unwrap().len(), 0);
    }

    #[test]
    fn integers_are_rounded_to_floats_once() {
        // Through f64 first it would be a tie, and go down.
        let n = (1i128 << 60) + (1 << 36) + 1;
        let made = Array::of_numbers(ElementType::Float32, vec![1], &Numbers::Integers(vec![n]));
        let up = 2f32.powi(60) + 2f32.powi(37);
        assert_eq!(made.unwrap().to_vec::<f32>().unwrap(), [up]);
        let n = (1i128 << 60) + (1 << 52) + 1;
        let made = Array::of_numbers(ElementType::BFloat16, vec![1], &Numbers::Integers(vec![n]));
        assert_eq!(
            made.unwrap().numbers().unwrap(),
            Numbers::Floats(vec![2f64.powi(60) + 2f64.powi(53)])
        );
    }

    #[test]
    fn values_too_large_are_infinity() {
        for (exponent, mantissa) in [(5, 10), (8, 7)] {
            let infinity = encode(f64::INFINITY, exponent, mantissa);
            assert_eq!(encode(1e300, exponent, mantissa), infinity);
            assert_eq!(encode(-f64::MAX, exponent, mantissa), infinity | 0x8000);
            assert_eq!(encode(5e-324, exponent, mantissa), 0);
        }
    }
}
