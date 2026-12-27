//! The operators on the CPU: plain loops, written to give the right numbers and not to be fast.
//! They are the reference for the kernels of the GPU, and what a `Runner` falls back to.
//!
//! One file for each family. An operator is a function from a [`Call`] to its outputs. Floats of
//! every size are computed as f64 and integers as i128, then rounded or wrapped to their type.

mod data;

use std::cell::Cell;

use super::value::{Array, Numbers, Value, count};
use super::{ElementType, proto};
use crate::{Error, Result};

/// A node of the model, on its own: the file it came from can be dropped.
pub(crate) struct Node {
    pub name: String,
    pub op: String,
    /// The version of its operator set.
    pub opset: i64,
    /// By name; an empty one is an optional input that is left out.
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attributes: Vec<Attribute>,
}

pub(crate) struct Attribute {
    pub name: String,
    /// `proto::AttributeType`, or 0 when the file does not say.
    pub kind: i32,
    pub float: f32,
    pub int: i64,
    pub floats: Vec<f32>,
    pub ints: Vec<i64>,
    pub text: Vec<u8>,
    pub tensor: Option<Array>,
    pub graph: Option<super::runner::Graph>,
}

/// What is left of the memory a run may take.
pub(crate) struct Room {
    pub left: Cell<u64>,
}

/// One node with the values it reads.
pub(crate) struct Call<'a> {
    pub node: &'a Node,
    pub inputs: Vec<Option<&'a Value>>,
    pub room: &'a Room,
}

impl<'a> Call<'a> {
    pub fn invalid(&self, what: impl std::fmt::Display) -> Error {
        Error::Value(format!(
            "ONNX node {:?} ({}): {what}",
            self.node.name, self.node.op
        ))
    }

    pub fn unsupported(&self, what: impl std::fmt::Display) -> Error {
        Error::Unsupported(format!(
            "ONNX node {:?} ({}): {what}",
            self.node.name, self.node.op
        ))
    }

    /// The number of elements of a tensor this node is about to make, if there is room for it and
    /// for the numbers it is computed with. Every kernel asks before it allocates.
    pub fn elements(&self, shape: &[usize]) -> Result<usize> {
        let bytes = count(shape).and_then(|n| u64::try_from(n).ok()?.checked_mul(16));
        match bytes {
            Some(bytes) if bytes <= self.room.left.get() => Ok(count(shape).unwrap_or(0)),
            _ => Err(self.unsupported(format!(
                "a tensor of {shape:?} is more than the memory this run may take"
            ))),
        }
    }

    pub fn optional(&self, index: usize) -> Result<Option<&'a Array>> {
        match self.inputs.get(index).copied().flatten() {
            None => Ok(None),
            Some(Value::Array(array)) => Ok(Some(array)),
            Some(_) => Err(self.invalid(format!("input {index} is not a tensor"))),
        }
    }

    pub fn array(&self, index: usize) -> Result<&'a Array> {
        self.optional(index)?
            .ok_or_else(|| self.invalid(format!("input {index} is missing")))
    }

    /// All inputs, of an operator that takes any number of them.
    pub fn arrays(&self) -> Result<Vec<&'a Array>> {
        if self.inputs.is_empty() {
            return Err(self.invalid("no inputs"));
        }
        (0..self.inputs.len()).map(|i| self.array(i)).collect()
    }

    /// The elements of an input that must be of floats.
    pub fn floats(&self, index: usize) -> Result<Vec<f64>> {
        let array = self.array(index)?;
        match array.numbers()? {
            Numbers::Floats(floats) => Ok(floats),
            Numbers::Integers(_) => Err(self.invalid(format!(
                "input {index} is of {}, needs floats",
                array.element_type()
            ))),
        }
    }

    /// The elements of an optional input of int32 or int64: a shape, axes, indices.
    pub fn ints(&self, index: usize) -> Result<Option<Vec<i64>>> {
        let Some(array) = self.optional(index)? else {
            return Ok(None);
        };
        match (array.element_type(), array.numbers()?) {
            (ElementType::Int32 | ElementType::Int64, Numbers::Integers(v)) => {
                Ok(Some(v.into_iter().map(|v| v as i64).collect()))
            }
            (other, _) => Err(self.invalid(format!("input {index} is of {other}, needs int64"))),
        }
    }

    /// One number, of an input that may be of any type.
    pub fn single(&self, index: usize) -> Result<Option<f64>> {
        let Some(array) = self.optional(index)? else {
            return Ok(None);
        };
        match array.numbers()? {
            Numbers::Floats(v) if v.len() == 1 => Ok(Some(v[0])),
            Numbers::Integers(v) if v.len() == 1 => Ok(Some(v[0] as f64)),
            _ => Err(self.invalid(format!(
                "input {index} is {:?}, needs one value",
                array.shape()
            ))),
        }
    }

    pub fn attribute(
        &self,
        name: &str,
        kind: proto::AttributeType,
    ) -> Result<Option<&'a Attribute>> {
        let found = self.node.attributes.iter().find(|a| a.name == name);
        match found {
            Some(a) if a.kind != 0 && a.kind != kind as i32 => Err(self.invalid(format!(
                "attribute {name} is of type {}, not {} ({kind:?})",
                a.kind, kind as i32
            ))),
            _ => Ok(found),
        }
    }

    pub fn int(&self, name: &str, default: i64) -> Result<i64> {
        Ok(self
            .attribute(name, proto::AttributeType::Int)?
            .map_or(default, |a| a.int))
    }

    pub fn float(&self, name: &str, default: f32) -> Result<f64> {
        let found = self.attribute(name, proto::AttributeType::Float)?;
        Ok(f64::from(found.map_or(default, |a| a.float)))
    }

    pub fn list(&self, name: &str) -> Result<Option<&'a [i64]>> {
        Ok(self
            .attribute(name, proto::AttributeType::Ints)?
            .map(|a| a.ints.as_slice()))
    }

    pub fn text(&self, name: &str, default: &'a str) -> Result<&'a str> {
        match self.attribute(name, proto::AttributeType::String)? {
            Some(a) => std::str::from_utf8(&a.text)
                .map_err(|_| self.invalid(format!("attribute {name} is not UTF-8"))),
            None => Ok(default),
        }
    }

    /// An axis of `rank` dimensions, counted from the end when negative.
    pub fn axis(&self, axis: i64, rank: usize) -> Result<usize> {
        let from_start = if axis < 0 {
            axis.checked_add(rank as i64)
        } else {
            Some(axis)
        };
        from_start
            .and_then(|a| usize::try_from(a).ok())
            .filter(|a| *a < rank)
            .ok_or_else(|| self.invalid(format!("axis {axis} of {rank} dimensions")))
    }

    /// Different axes, in the order given.
    pub fn axes(&self, axes: &[i64], rank: usize) -> Result<Vec<usize>> {
        let mut found = Vec::new();
        for axis in axes {
            let axis = self.axis(*axis, rank)?;
            if found.contains(&axis) {
                return Err(self.invalid(format!("axes {axes:?} have one twice")));
            }
            found.push(axis);
        }
        Ok(found)
    }

    /// The shape that inputs of these shapes broadcast to.
    pub fn broadcast(&self, shapes: &[&[usize]]) -> Result<Vec<usize>> {
        let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut out = vec![1; rank];
        for shape in shapes {
            for (o, d) in out[rank - shape.len()..].iter_mut().zip(*shape) {
                match (*o, *d) {
                    (_, 1) => {}
                    (1, d) => *o = d,
                    (o, d) if o == d => {}
                    _ => return Err(self.invalid(format!("shapes {shapes:?} do not broadcast"))),
                }
            }
        }
        Ok(out)
    }

    pub fn result(&self, like: &Array, shape: Vec<usize>, floats: Vec<f64>) -> Result<Vec<Value>> {
        let numbers = Numbers::Floats(floats);
        Ok(vec![
            Array::of_numbers(like.element_type(), shape, &numbers)?.into(),
        ])
    }
}

/// How far apart the elements next to each other in each dimension are.
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (1..shape.len()).rev() {
        strides[axis - 1] = strides[axis] * shape[axis].max(1);
    }
    strides
}

/// For each element of a tensor of `shape`, in order, `first` plus its position times `strides`.
pub(crate) fn walk(shape: &[usize], first: isize, strides: &[isize]) -> Vec<usize> {
    let total = count(shape).unwrap_or(0);
    let mut offsets = Vec::with_capacity(total);
    let mut position = vec![0; shape.len()];
    let mut offset = first;
    for _ in 0..total {
        offsets.push(offset as usize);
        for axis in (0..shape.len()).rev() {
            position[axis] += 1;
            offset += strides[axis];
            if position[axis] < shape[axis] {
                break;
            }
            offset -= strides[axis] * shape[axis] as isize;
            position[axis] = 0;
        }
    }
    offsets
}

/// Where a tensor of shape `from`, broadcast to `to`, has each element.
pub(crate) fn spread(from: &[usize], to: &[usize]) -> Vec<usize> {
    let mut all = vec![0; to.len()];
    let skipped = to.len() - from.len();
    for (axis, stride) in strides(from).into_iter().enumerate() {
        if from[axis] != 1 {
            all[skipped + axis] = stride as isize;
        }
    }
    walk(to, 0, &all)
}

type Kernel = fn(&Call) -> Result<Vec<Value>>;

/// The function of an operator of ONNX's own domain. If is the runner's.
pub(crate) fn kernel(op: &str) -> Option<Kernel> {
    Some(match op {
        "Identity" => data::identity,
        "Dropout" => data::dropout,
        "Constant" => data::constant,
        "ConstantOfShape" => data::constant_of_shape,
        "Shape" => data::shape,
        "Range" => data::range,
        "EyeLike" => data::eye_like,
        "Reshape" => data::reshape,
        "Flatten" => data::flatten,
        "Squeeze" => data::squeeze,
        "Unsqueeze" => data::unsqueeze,
        "Transpose" => data::transpose,
        "Expand" => data::expand,
        "Concat" => data::concat,
        "Split" => data::split,
        "Slice" => data::slice,
        "Gather" => data::gather,
        "Pad" => data::pad,
        _ => return None,
    })
}
