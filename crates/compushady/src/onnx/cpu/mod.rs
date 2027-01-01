//! The operators on the CPU: plain loops, written to give the right numbers and not to be fast.
//! They are the reference for the kernels of the GPU, and what a `Runner` falls back to.
//!
//! One file for each family. An operator is a function from a [`Call`] to its outputs. Floats of
//! every size are computed as f64 and integers as i128, then rounded or wrapped to their type.

mod attention;
mod data;
mod einsum;
mod elementwise;
mod index;
mod logic;
mod loss;
mod matrix;
mod order;
mod rearrange;
mod recurrent;
mod reduce;
mod resize;
mod scatter;
mod window;

use std::cell::Cell;
use std::ops::Range;

use super::graph::few_dimensions;
use super::value::{Array, Numbers, Value, count, element_size};
use super::{ElementType, proto};
use crate::{Error, Result};

pub(crate) use elementwise::gelu;
pub(crate) use resize::nearest_places;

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
    /// The place in its graph of the node of the file that this one is, or is a part of.
    pub part_of: usize,
    /// The operator that the file has for it: of this node, or of the one it is a part of.
    pub file_op: String,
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

/// What is left of the memory a run may take, and of the passes of its loops.
pub(crate) struct Room {
    pub left: Cell<u64>,
    passes: Cell<u64>,
    /// When the time of the run is over, if there is a limit.
    end: Option<Moment>,
    /// How much is computed until the next look at the clock.
    until: Cell<usize>,
}

/// The multiplications between two looks at the clock: a few milliseconds.
const WORK: usize = 1 << 20;

/// A point in time, in milliseconds from another one.
#[derive(Clone, Copy)]
struct Moment(f64);

impl Moment {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn now() -> Moment {
        #[cfg(test)]
        tests::ASKED.set(tests::ASKED.get() + 1);
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let start = START.get_or_init(std::time::Instant::now);
        Moment(start.elapsed().as_secs_f64() * 1e3)
    }

    /// The clock of the system, which every kind of worker has. It may be set while a model runs.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    fn now() -> Moment {
        Moment(js_sys::Date::now())
    }
}

impl Room {
    /// With no limit but that of the memory.
    pub fn new(bytes: u64) -> Room {
        Room {
            left: Cell::new(bytes),
            passes: Cell::new(u64::MAX),
            end: None,
            until: Cell::new(WORK),
        }
    }

    /// With at most so many passes of loops, and an end to its time.
    pub fn limited(bytes: u64, passes: u64, time: Option<std::time::Duration>) -> Room {
        let end = time.map(|time| Moment(Moment::now().0 + time.as_secs_f64() * 1e3));
        Room {
            passes: Cell::new(passes),
            end,
            ..Room::new(bytes)
        }
    }

    /// Counts one pass of a loop.
    pub fn pass(&self) -> Result<()> {
        let left = self.passes.get().checked_sub(1).ok_or_else(|| {
            Error::Unsupported("the loops of the run make more passes than they may".into())
        })?;
        self.passes.set(left);
        self.in_time()
    }

    /// An error once the time of the run is over.
    pub fn in_time(&self) -> Result<()> {
        match self.end {
            // Not only after it: with no time at all the clock may not have moved yet.
            Some(end) if Moment::now().0 >= end.0 => Err(Error::Unsupported(
                "the run takes more time than it may".into(),
            )),
            _ => Ok(()),
        }
    }

    /// Counts the multiplications that a kernel is about to do, or what takes as long, and looks at
    /// the clock now and then. Kernels whose work is in proportion to the memory of their inputs and
    /// outputs need not: what a run may take is a limit to those. Products for `steps` saturate, as
    /// a usize can have 32 bits.
    #[inline]
    pub fn work(&self, steps: usize) -> Result<()> {
        match self.until.get().checked_sub(steps) {
            Some(left) => {
                self.until.set(left);
                Ok(())
            }
            None => self.enough_work(),
        }
    }

    #[cold]
    fn enough_work(&self) -> Result<()> {
        self.until.set(WORK);
        self.in_time()
    }

    /// `count` times `each` steps, in parts that each count as [`work`](Self::work) before they are
    /// done: small steps would take longer to count than to do.
    #[inline]
    pub fn rounds(&self, count: usize, each: usize) -> impl Iterator<Item = Result<Range<usize>>> {
        // Mostly they are few: no division then.
        let most = match count.saturating_mul(each) {
            ..=WORK => count,
            _ => (WORK / each).max(1),
        };
        let mut from = 0usize;
        std::iter::from_fn(move || {
            let part = from..count.min(from.saturating_add(most));
            from = part.end;
            (!part.is_empty()).then(|| {
                self.work(part.len().saturating_mul(each))?;
                Ok(part)
            })
        })
    }

    /// Takes the bytes of a value from what is left.
    pub fn take(&self, bytes: u64, name: &str) -> Result<()> {
        let left = self.left.get().checked_sub(bytes).ok_or_else(|| {
            let what = match name.starts_with(super::rewrite::INSIDE) {
                true => "a value inside of it".to_string(),
                false => format!("ONNX value {name:?}"),
            };
            Error::Unsupported(format!("{what}: the run takes more memory than it may"))
        })?;
        self.left.set(left);
        Ok(())
    }

    /// Gives them back.
    pub fn give(&self, bytes: u64) {
        self.left.set(self.left.get() + bytes);
    }

    /// For values that go together.
    pub fn holding(&self) -> Holding<'_> {
        Holding {
            room: self,
            bytes: 0,
        }
    }
}

/// Bytes taken from a room, which has them back when this is dropped: also when a node fails.
pub(crate) struct Holding<'a> {
    pub room: &'a Room,
    bytes: u64,
}

impl Holding<'_> {
    /// Takes the bytes of one more value.
    pub fn take(&mut self, bytes: u64, name: &str) -> Result<()> {
        self.room.take(bytes, name)?;
        self.bytes += bytes;
        Ok(())
    }

    /// Gives all of them back now.
    pub fn clear(&mut self) {
        self.room.give(std::mem::take(&mut self.bytes));
    }
}

impl Drop for Holding<'_> {
    fn drop(&mut self) {
        self.clear();
    }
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
        few_dimensions(shape.len(), || "a tensor".into())?;
        // ONNX sizes are int64, and no Vec is larger than isize::MAX bytes.
        let sized = shape.iter().all(|d| *d as u64 <= i64::MAX as u64);
        let found = count(shape).filter(|n| {
            let bytes = (*n as u64).checked_mul(16);
            sized && bytes.is_some_and(|b| b <= self.room.left.get().min(isize::MAX as u64))
        });
        found.ok_or_else(|| self.too_large(shape))
    }

    fn too_large(&self, shape: impl std::fmt::Debug) -> Error {
        self.unsupported(format!(
            "a tensor of {shape:?} is more than the memory this run may take"
        ))
    }

    /// Asks for the room of copies of these strings: [`elements`](Self::elements) does not know
    /// how long they are.
    pub fn strings_fit<'s>(&self, strings: impl IntoIterator<Item = &'s String>) -> Result<()> {
        let mut left = self.room.left.get().min(isize::MAX as u64);
        for string in strings {
            left = left
                .checked_sub(string.len() as u64 + 24)
                .ok_or_else(|| self.too_large("strings"))?;
        }
        Ok(())
    }

    /// Asks for the room of a copy of an input's elements, `size` bytes each. An input can have
    /// more of them than the output, or than an output that has none.
    pub fn copies_fit(&self, array: &Array, size: usize) -> Result<()> {
        let bytes = (array.len() as u64).saturating_mul(size as u64);
        self.bytes_fit(bytes, array.shape())
    }

    /// Asks for the room of this many bytes of copies of tensors of the shapes in `of`.
    pub fn bytes_fit(&self, bytes: u64, of: impl std::fmt::Debug) -> Result<()> {
        match bytes <= self.room.left.get().min(isize::MAX as u64) {
            true => Ok(()),
            false => Err(self.too_large(of)),
        }
    }

    /// Refuses bools and strings, which no operator of numbers takes.
    pub fn numeric(&self, arrays: &[&Array]) -> Result<()> {
        let odd = |a: &&Array| matches!(a.element_type(), ElementType::Bool | ElementType::String);
        match arrays.iter().copied().find(odd) {
            Some(array) => Err(self.invalid(format!("an input of {}", array.element_type()))),
            None => Ok(()),
        }
    }

    /// Refuses inputs of another type than the first one's.
    pub fn same_type(&self, first: &Array, others: &[Option<&Array>]) -> Result<()> {
        let kind = first.element_type();
        let odd = |other: &&Array| other.element_type() != kind;
        match others.iter().copied().flatten().find(odd) {
            Some(other) => {
                Err(self.invalid(format!("inputs of {kind} and {}", other.element_type())))
            }
            None => Ok(()),
        }
    }

    /// [`Array::numbers`], if there is room for them.
    pub fn numbers(&self, array: &Array) -> Result<Numbers> {
        let size = match array.element_type().is_float() {
            true => size_of::<f64>(),
            false => size_of::<i128>(),
        };
        self.copies_fit(array, size)?;
        array.numbers()
    }

    /// [`Array::take`], if there is room for the strings it copies.
    pub fn take(
        &self,
        array: &Array,
        shape: Vec<usize>,
        offsets: &[usize],
        fill: Option<&Array>,
    ) -> Result<Array> {
        if let Some(strings) = array.strings() {
            let fill = fill.and_then(Array::strings).and_then(<[String]>::first);
            let empty = String::new();
            self.strings_fit(offsets.iter().map(|at| match *at {
                usize::MAX => fill.unwrap_or(&empty),
                at => &strings[at],
            }))?;
        }
        Ok(array.take(shape, offsets, fill))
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
        match self.numbers(array)? {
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
        match (array.element_type(), self.numbers(array)?) {
            (ElementType::Int32 | ElementType::Int64, Numbers::Integers(v)) => {
                Ok(Some(v.into_iter().map(|v| v as i64).collect()))
            }
            (other, _) => Err(self.invalid(format!("input {index} is of {other}, needs int64"))),
        }
    }

    /// [`ints`](Self::ints) that are one for each dimension: not more than a tensor has.
    pub fn dimensions(&self, index: usize) -> Result<Option<Vec<i64>>> {
        // Before the elements are copied.
        if let Some(array) = self.optional(index)? {
            few_dimensions(array.len(), || format!("input {index}"))?;
        }
        self.ints(index)
    }

    /// One number, of an input that may be of any type.
    pub fn single(&self, index: usize) -> Result<Option<f64>> {
        let Some(array) = self.optional(index)? else {
            return Ok(None);
        };
        // Before the elements are copied.
        if array.len() != 1 {
            return Err(self.invalid(format!(
                "input {index} is {:?}, needs one value",
                array.shape()
            )));
        }
        Ok(Some(match self.numbers(array)? {
            Numbers::Floats(v) => v[0],
            Numbers::Integers(v) => v[0] as f64,
        }))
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

    /// An attribute of 0 or 1.
    pub fn flag(&self, name: &str, default: bool) -> Result<bool> {
        match self.int(name, default.into())? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(self.invalid(format!("{name} {other}, not 0 or 1"))),
        }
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
        few_dimensions(axes.len(), || "axes".into())?;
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

    /// An index into `size` elements, counted from the end when negative.
    pub fn place(&self, index: i64, size: usize) -> Result<usize> {
        let at = if index < 0 {
            index.saturating_add(size as i64)
        } else {
            index
        };
        let at = usize::try_from(at).ok().filter(|at| *at < size);
        at.ok_or_else(|| self.invalid(format!("index {index} of {size}")))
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
    let mut strides = vec![1usize; shape.len()];
    for axis in (1..shape.len()).rev() {
        // Saturates only in an empty tensor, where nothing is read.
        strides[axis - 1] = strides[axis].saturating_mul(shape[axis].max(1));
    }
    strides
}

/// Those of [`strides`] as [`walk`] takes them.
pub(crate) fn signed(strides: Vec<usize>) -> Vec<isize> {
    strides.into_iter().map(|s| s as isize).collect()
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

fn is_unsigned(element_type: ElementType) -> bool {
    use ElementType::*;
    matches!(element_type, Uint8 | Uint16 | Uint32 | Uint64)
}

/// The smallest and the largest number of a type of integers, or of booleans.
fn ends(element_type: ElementType) -> (i128, i128) {
    let bits = match element_type {
        ElementType::Bool => 1,
        other => 8 * element_size(other).expect("an integer"),
    };
    if element_type == ElementType::Bool || is_unsigned(element_type) {
        (0, (1 << bits) - 1)
    } else {
        (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    }
}

/// A tensor of no elements.
fn nothing(element_type: ElementType, shape: Vec<usize>) -> Result<Value> {
    Ok(Array::of_numbers(element_type, shape, &Numbers::Integers(Vec::new()))?.into())
}

pub(crate) type Kernel = fn(&Call) -> Result<Vec<Value>>;

/// The function of an operator of ONNX's own domain. Those with graphs are `control`'s.
pub(crate) fn kernel(op: &str) -> Option<Kernel> {
    Some(match op {
        "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Pow" | "Max" | "Min" | "Sum" | "Mean" => {
            elementwise::arithmetic
        }
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" => logic::compare,
        "And" | "Or" | "Xor" => logic::both,
        "Not" => logic::not,
        "IsInf" | "IsNaN" => logic::is,
        "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "BitShift" => logic::bits,
        "BitwiseNot" => logic::bitwise_not,
        "BitCast" => logic::bit_cast,
        "Where" => elementwise::choose,
        "Clip" => elementwise::clip,
        "Cast" => elementwise::cast,
        "CastLike" => elementwise::cast_like,
        "Relu" | "Sigmoid" | "HardSigmoid" | "HardSwish" | "LeakyRelu" | "Tanh" | "Sqrt"
        | "Exp" | "Log" | "Erf" | "Reciprocal" | "Softplus" | "Expm1" | "Log1p" | "Abs" | "Neg"
        | "Sign" | "Ceil" | "Floor" | "Round" | "Sin" | "Cos" | "Tan" | "Asin" | "Acos"
        | "Atan" | "Sinh" | "Cosh" | "Asinh" | "Acosh" | "Atanh" | "Elu" | "Selu" | "Celu"
        | "Gelu" | "Mish" | "Swish" | "Softsign" | "ThresholdedRelu" | "Shrink" => {
            elementwise::unary
        }
        "PRelu" => elementwise::p_relu,
        "Conv" => window::conv,
        "ConvTranspose" => window::conv_transpose,
        "MaxPool" => window::max_pool,
        "AveragePool" => window::average_pool,
        "GlobalAveragePool" => window::global_average_pool,
        "Gemm" => matrix::gemm,
        "MatMul" => matrix::mat_mul,
        "Einsum" => einsum::einsum,
        "Softmax" | "LogSoftmax" | "Hardmax" => matrix::softmax,
        "ReduceMean" | "ReduceMax" | "ReduceL2" | "ReduceSum" | "ReduceProd" | "ReduceMin"
        | "ReduceL1" | "ReduceLogSum" | "ReduceLogSumExp" | "ReduceSumSquare" => reduce::reduce,
        "ArgMax" | "ArgMin" => reduce::arg,
        "CumSum" | "CumProd" | "LogCumSumExp" => reduce::cumulate,
        "BatchNormalization" => matrix::batch_normalization,
        "Det" => matrix::det,
        "Resize" | "Upsample" => resize::resize,
        "Identity" => data::identity,
        "Dropout" => data::dropout,
        "Constant" => data::constant,
        "ConstantOfShape" => data::constant_of_shape,
        "Shape" => data::shape,
        "Size" => data::size,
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
        "Gather" => index::gather,
        "GatherElements" => index::gather_elements,
        "GatherND" => index::gather_nd,
        "Compress" => index::compress,
        "NonZero" => index::non_zero,
        "OneHot" => index::one_hot,
        "ScatterElements" | "Scatter" => scatter::scatter_elements,
        "ScatterND" => scatter::scatter_nd,
        "TensorScatter" => scatter::tensor_scatter,
        "Pad" => data::pad,
        "Trilu" => rearrange::trilu,
        "Tile" => rearrange::tile,
        "DepthToSpace" | "SpaceToDepth" => rearrange::depth_and_space,
        "ReverseSequence" => rearrange::reverse_sequence,
        "CenterCropPad" => rearrange::center_crop_pad,
        "TopK" => order::top_k,
        "Unique" => order::unique,
        "NegativeLogLikelihoodLoss" | "SoftmaxCrossEntropyLoss" => loss::loss,
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => loss::window,
        "AffineGrid" => loss::affine_grid,
        "LpNormalization" => matrix::lp_normalization,
        "LRN" => matrix::local_response,
        "GeGLU" | "SwiGLU" => elementwise::gated,
        "LinearAttention" => recurrent::linear_attention,
        "CausalConvWithState" => recurrent::causal_conv,
        "GroupedMatMul" => recurrent::grouped_mat_mul,
        super::rewrite::FLOATS => elementwise::only_floats,
        super::rewrite::SAME => data::same,
        super::rewrite::ATTENTION_BIAS => attention::bias,
        _ => return None,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::value::Scalar;
    use crate::onnx::{Model, Runner, RunnerOptions};
    use std::time::Duration;

    thread_local! {
        /// How often this thread has looked at the clock.
        pub static ASKED: Cell<usize> = const { Cell::new(0) };
    }

    /// The `outputs` values of one node of `op` over `inputs`, with `memory` bytes to run in.
    pub(crate) fn run_in(
        memory: u64,
        opset: i64,
        op: &str,
        inputs: &[Value],
        attributes: &[Attr],
        outputs: usize,
    ) -> Result<Vec<Value>> {
        let mut b = ModelBuilder::new(opset);
        let names: Vec<String> = (0..inputs.len()).map(|i| format!("i{i}")).collect();
        let made: Vec<String> = (0..outputs).map(|i| format!("o{i}")).collect();
        for name in &names {
            // No type and no shape in the file: any value is taken.
            b.input_of(name, 0, None);
        }
        for name in &made {
            b.output_of(name, 0, None);
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let made: Vec<&str> = made.iter().map(String::as_str).collect();
        b.node(op, &names, &made, attributes);
        let options = RunnerOptions::default().memory(memory);
        let runner = Runner::new(&Model::load(&b.build())?, options)?;
        let inputs: Vec<(&str, Value)> = names.iter().copied().zip(inputs.to_vec()).collect();
        Ok(runner.run(&inputs)?.into_iter().map(|(_, v)| v).collect())
    }

    /// The only output of a node.
    pub(crate) fn run(
        opset: i64,
        op: &str,
        inputs: &[Value],
        attributes: &[Attr],
    ) -> Result<Array> {
        let made = run_in(4 << 30, opset, op, inputs, attributes, 1)?;
        Ok(made[0].array().expect("a tensor").clone())
    }

    fn with_call(test: impl FnOnce(&Call)) {
        let node = Node {
            name: "n".into(),
            op: "Op".into(),
            opset: 13,
            inputs: Vec::new(),
            outputs: Vec::new(),
            attributes: Vec::new(),
            part_of: 0,
            file_op: "Op".into(),
        };
        let room = Room::new(1000);
        test(&Call {
            node: &node,
            inputs: Vec::new(),
            room: &room,
        });
    }

    pub(crate) fn texts(shape: &[usize]) -> Value {
        let strings = vec![String::from("a"); shape.iter().product()];
        Array::from_strings(shape, strings).unwrap().into()
    }

    /// The only output of a node, as its shape and elements.
    pub(crate) fn made<T: Scalar>(
        opset: i64,
        op: &str,
        inputs: &[Value],
        attributes: &[Attr],
    ) -> (Vec<usize>, Vec<T>) {
        let array = run(opset, op, inputs, attributes).unwrap();
        (array.shape().to_vec(), array.to_vec().unwrap())
    }

    /// The error of a node that the model or the inputs are to blame for.
    pub(crate) fn wrong(opset: i64, op: &str, inputs: &[Value], attributes: &[Attr]) -> String {
        match run(opset, op, inputs, attributes) {
            Err(Error::Value(what)) => what,
            other => panic!("{op}: {other:?}"),
        }
    }

    /// [`wrong`] for this reason and no other.
    pub(crate) fn wrong_for(
        reason: &str,
        opset: i64,
        op: &str,
        inputs: &[Value],
        attributes: &[Attr],
    ) {
        let what = wrong(opset, op, inputs, attributes);
        assert!(what.contains(reason), "{what}, not {reason}");
    }

    /// The error of a node that asks for what we do not do.
    pub(crate) fn refused(opset: i64, op: &str, inputs: &[Value], attributes: &[Attr]) -> String {
        match run(opset, op, inputs, attributes) {
            Err(Error::Unsupported(what)) => what,
            other => panic!("{op}: {other:?}"),
        }
    }

    /// Too large to multiply by another such size: 2^40 where a size has 64 bits.
    pub(crate) const HUGE: usize = 1 << (usize::BITS * 5 / 8);

    pub(crate) fn value<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
        Array::new(shape, elements).unwrap().into()
    }

    /// A tensor of one dimension.
    pub(crate) fn line<T: Scalar>(elements: &[T]) -> Value {
        value(&[elements.len()], elements)
    }

    /// 0, 1, 2 and so on, in this shape.
    pub(crate) fn counting(shape: &[usize]) -> Value {
        let n = shape.iter().product();
        value(shape, &(0..n).map(|i| i as f32).collect::<Vec<_>>())
    }

    pub(crate) fn empty(shape: &[usize]) -> Value {
        value::<f32>(shape, &[])
    }

    pub(crate) fn strings(values: &[&str]) -> Value {
        let values: Vec<String> = values.iter().map(|s| s.to_string()).collect();
        Array::from_strings(&[values.len()], values).unwrap().into()
    }

    /// Elements of a type that Rust does not have, from their bits.
    pub(crate) fn bits(kind: ElementType, bytes: &[u8]) -> Value {
        let size = element_size(kind).unwrap();
        let made = Array::from_bytes(kind, &[bytes.len() / size], bytes.to_vec());
        made.unwrap().into()
    }

    /// The node does not find room in this much memory, and does in 1 MB.
    pub(crate) fn needs_room(
        memory: u64,
        opset: i64,
        op: &str,
        inputs: &[Value],
        attributes: &[Attr],
    ) {
        let error = run_in(memory, opset, op, inputs, attributes, 1).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("memory this run may take"),
            "{op}: {message}"
        );
        run_in(1 << 20, opset, op, inputs, attributes, 1).unwrap();
    }

    #[test]
    fn only_a_limit_looks_at_the_clock() {
        let asked = |time: Option<Duration>| {
            let before = ASKED.get();
            let room = Room::limited(1000, u64::MAX, time);
            let start = ASKED.get();
            for _ in 0..4 * WORK {
                room.work(1).unwrap();
            }
            let small = ASKED.get();
            room.work(usize::MAX).unwrap();
            room.pass().unwrap();
            room.in_time().unwrap();
            [start - before, small - start, ASKED.get() - small]
        };
        assert_eq!(asked(None), [0, 0, 0]);
        // Once for each `WORK` steps, or a little less often.
        assert_eq!(asked(Some(Duration::MAX)), [1, 3, 3]);
        // Nor does a run.
        let mut b = ModelBuilder::new(21);
        b.input("x", &[-1, -1]).output("y", &[-1, -1]);
        b.node("MatMul", &["x", "x"], &["y"], &[]);
        let run = |options: RunnerOptions| {
            let runner = Runner::new(&Model::load(&b.build()).unwrap(), options).unwrap();
            let before = ASKED.get();
            runner.run(&[("x", counting(&[128, 128]))]).unwrap();
            ASKED.get() - before
        };
        assert_eq!(run(RunnerOptions::default()), 0);
        // At the start, before the node, and after 2^20 of 2^21 multiplications.
        assert_eq!(run(RunnerOptions::default().time(Duration::MAX)), 3);
    }

    #[test]
    fn rounds_come_in_parts() {
        let room = Room::limited(1000, u64::MAX, Some(Duration::MAX));
        let parts = |count: usize, each: usize| {
            let parts = room.rounds(count, each).map(Result::unwrap);
            parts.map(|p| (p.start, p.end)).collect::<Vec<_>>()
        };
        assert_eq!(parts(0, 5), []);
        assert_eq!(parts(5, 0), [(0, 5)]);
        assert_eq!(parts(5, WORK / 2), [(0, 2), (2, 4), (4, 5)]);
        assert_eq!(parts(2, usize::MAX), [(0, 1), (1, 2)]);
        let mut most = room.rounds(usize::MAX, usize::MAX);
        assert_eq!(most.next().unwrap().unwrap(), 0..1);
        let late = Room::limited(1000, u64::MAX, Some(Duration::ZERO));
        assert!(late.rounds(3, WORK).any(|part| part.is_err()));
    }

    #[test]
    fn a_time_limit_ends_the_work() {
        let room = Room::limited(1000, u64::MAX, Some(Duration::ZERO));
        assert!(room.in_time().is_err());
        assert!(room.pass().is_err());
        assert!((0..=WORK).any(|_| room.work(1).is_err()));
        let room = Room::limited(1000, 1, Some(Duration::MAX));
        room.pass().unwrap();
        assert!(room.pass().unwrap_err().to_string().contains("passes"));
    }

    #[test]
    fn a_runner_has_the_operators_of_a_session() {
        for op in crate::onnx::graph::SUPPORTED {
            assert!(*op == "If" || kernel(op).is_some(), "{op}");
        }
    }

    #[test]
    fn axes_count_from_the_end() {
        with_call(|call| {
            assert_eq!(call.axis(-3, 3).unwrap(), 0);
            assert_eq!(call.axis(2, 3).unwrap(), 2);
            for axis in [3, -4, i64::MIN, i64::MAX] {
                assert!(call.axis(axis, 3).is_err(), "{axis}");
            }
            assert!(call.axis(0, 0).is_err());
            assert_eq!(call.axes(&[-1, 0], 3).unwrap(), [2, 0]);
            assert!(call.axes(&[1, -2], 3).is_err());
        });
    }

    #[test]
    fn a_tensor_needs_room() {
        with_call(|call| {
            assert_eq!(call.elements(&[62]).unwrap(), 62);
            assert!(call.elements(&[63]).is_err());
            assert_eq!(
                call.elements(&[1 << (usize::BITS - 2), 0, 1000]).unwrap(),
                0
            );
            assert!(call.elements(&[1 << (usize::BITS / 2); 2]).is_err());
            assert!(call.elements(&[usize::MAX, 2]).is_err());
            // A dimension ONNX cannot say.
            assert!(call.elements(&[0, usize::MAX]).is_err());
        });
    }

    #[test]
    fn a_huge_memory_limit_is_no_panic() {
        // More than a Vec can hold.
        let shape = Array::new(&[1], &[(isize::MAX / 8) as i64]).unwrap();
        let x = Array::new(&[1], &[1.0f32]).unwrap();
        let made = run_in(u64::MAX, 13, "Expand", &[x.into(), shape.into()], &[], 1);
        assert!(made.unwrap_err().to_string().contains("memory"));
    }

    #[test]
    fn strides_of_an_empty_tensor_do_not_overflow() {
        let huge = 1 << (usize::BITS - 2);
        assert_eq!(strides(&[0, huge, huge])[1], huge);
        assert_eq!(strides(&[2, 3, 4]), [12, 4, 1]);
    }

    #[test]
    fn shapes_broadcast() {
        with_call(|call| {
            assert_eq!(call.broadcast(&[&[3, 1, 0], &[4, 1]]).unwrap(), [3, 4, 0]);
            assert!(call.broadcast(&[&[0], &[2]]).is_err());
        });
    }
}
