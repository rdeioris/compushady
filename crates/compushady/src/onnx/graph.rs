//! Our own form of a model: values and nodes with typed attributes.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use super::passes::MOST_KERNELS;
use super::proto::{self, AttributeProto, AttributeType, GraphProto, ModelProto, NodeProto};
use super::view::View;
use super::{Dim, ElementType};
use crate::{Error, Result};

pub(crate) type ValueId = usize;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    /// Kept apart from the signed ones, whose arithmetic does not wrap as theirs. A Pow takes
    /// them as its exponent.
    U64(Vec<u64>),
    /// Kept apart from the integers, so that no shape arithmetic reads it.
    Bool(Vec<bool>),
}

/// What a buffer holds, 4 bytes an element. The integers of 32 and 64 bits are both `I32`: WGSL
/// has no others. int32 and int64 are not told apart, so a model that mixes them is accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Element {
    F32,
    I32,
    /// Booleans as the floats 1 and 0. A constant of them has `Data::F32` and this element.
    Mask,
}

impl Element {
    /// Of a tensor whose elements the file says are of this ONNX type.
    pub(crate) fn from_onnx(number: i32) -> Option<Element> {
        match number {
            proto::FLOAT => Some(Element::F32),
            proto::INT32 | proto::INT64 => Some(Element::I32),
            _ => None,
        }
    }
}

pub(crate) struct Value {
    pub name: String,
    /// The shape the file gives a graph input, if it does (`None` for every other value).
    pub declared: Option<Vec<Dim>>,
    /// Known for constants at once, for the rest after `passes::shapes`.
    pub shape: Option<Vec<usize>>,
    pub data: Option<Data>,
    /// Of what the caller or a node writes; `Graph::element` also knows that of constants.
    pub element: Element,
    /// Made between the nodes that one of the file becomes: its name is only for messages, and a
    /// value of the file may have the same.
    pub part: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Activation {
    pub min: Option<f32>,
    pub max: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
    /// The remainder with the sign of the divisor. Of floats only since operator set 28; before it
    /// they are not refused, as nothing else could be meant.
    Mod,
    /// The remainder with the sign of the dividend, C's `fmod`.
    Fmod,
    /// PRelu: the first, times the second where it is below 0.
    Slope,
}

/// What a `Compare` gives booleans of: a comparison of numbers, or And, Or or Xor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Comparison {
    Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    // Of booleans.
    And,
    Or,
    Xor,
}

impl Comparison {
    /// Whether it is of booleans, and not of numbers.
    pub(crate) fn of_booleans(self) -> bool {
        matches!(self, Comparison::And | Comparison::Or | Comparison::Xor)
    }
}

/// What a reduction makes of a block of values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Reduction {
    Mean,
    Max,
    Min,
    Sum,
    Product,
    /// The sum of the absolute values.
    L1,
    /// The square root of the sum of the squares.
    L2,
    SumOfSquares,
    /// The logarithm of the sum.
    LogSum,
    /// The logarithm of the sum of the exponentials.
    LogSumExp,
}

impl Reduction {
    /// The operator's name.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Reduction::Mean => "ReduceMean",
            Reduction::Max => "ReduceMax",
            Reduction::Min => "ReduceMin",
            Reduction::Sum => "ReduceSum",
            Reduction::Product => "ReduceProd",
            Reduction::L1 => "ReduceL1",
            Reduction::L2 => "ReduceL2",
            Reduction::SumOfSquares => "ReduceSumSquare",
            Reduction::LogSum => "ReduceLogSum",
            Reduction::LogSumExp => "ReduceLogSumExp",
        }
    }

    fn of(op: &str) -> Option<Reduction> {
        use Reduction::*;
        let all = [
            Mean,
            Max,
            Min,
            Sum,
            Product,
            L1,
            L2,
            SumOfSquares,
            LogSum,
            LogSumExp,
        ];
        all.into_iter().find(|reduction| reduction.name() == op)
    }
}

/// One step on the value `v` a kernel is about to write.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Unary {
    Clamp(Activation),
    Sigmoid,
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    /// `v * sigmoid(v)`, called SiLU or Swish.
    TimesSigmoid,
    /// `v * hard_sigmoid(v)`: HardSwish with 1/6 and 0.5.
    TimesHardSigmoid {
        alpha: f32,
        beta: f32,
    },
    LeakyRelu {
        alpha: f32,
    },
    /// `alpha * (exp(v) - 1)` below 0
    Elu {
        alpha: f32,
    },
    Tanh,
    Sqrt,
    Square,
    Exp,
    Log,
    Erf,
    /// `log(exp(v) + 1)`
    Softplus,
    Abs,
    Sign,
    Ceil,
    Floor,
    /// A half to the even one.
    Round,
    /// `v / (1 + |v|)`
    Softsign,
    /// `v / (1 + exp(-alpha * v))`; `alpha` is at least 1e-30 from 0.
    Swish {
        alpha: f32,
    },
    /// `v` above 0, `alpha * (exp(v / alpha) - 1)` below; `alpha` is above 0 and `1 / alpha`
    /// a normal f32.
    Celu {
        alpha: f32,
    },
    /// The approximation of Gelu by tanh.
    GeluTanh,
    /// `v` above `alpha`, 0 elsewhere.
    Threshold {
        alpha: f32,
    },
    /// 0 from `-bound` to `bound`; elsewhere `v`, moved by `bias` towards 0.
    Shrink {
        bias: f32,
        bound: f32,
    },
    /// One with a function of its own in the shader.
    Function(Function),
    /// `v op value`, or `value op v` when `reversed`. The value is finite, the operator not Pow,
    /// Max or Min.
    Scalar {
        op: Arithmetic,
        value: f32,
        reversed: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Function {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Asinh,
    Acosh,
    Atanh,
    Expm1,
    Log1p,
    Gelu,
    Mish,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pool {
    pub kernel: [usize; 2],
    pub strides: [usize; 2],
    /// top, left, bottom, right
    pub pads: [usize; 4],
    pub ceil: bool,
}

/// Where in the input a position of a Resize's output is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Coordinates {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
}

/// The mode of a Resize, with the nearest one's rounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Interpolation {
    Linear,
    Floor,
    Ceil,
    RoundPreferFloor,
    RoundPreferCeil,
}

/// What a Pad puts around its input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Fill {
    /// A finite one in a `Padded`; a `Pad` can still hold any.
    Value(f32),
    Edge,
    Reflect,
}

/// For every position of the output on one axis: the two input positions it lies between and
/// how far it is towards the second. Nearest has the same one twice.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Taps {
    pub low: Vec<usize>,
    pub high: Vec<usize>,
    pub weight: Vec<f32>,
}

pub(crate) enum Op {
    /// Conv and ConvTranspose. `weights` are `[out_channels][in / group][kh][kw]` for both.
    Conv {
        /// The input is spread by the stride: ConvTranspose.
        transposed: bool,
        /// Its tensors are `[N, C, W]`: H is 1 in the numbers here.
        line: bool,
        /// Rows and columns added at the end of a transposed output.
        output_padding: [usize; 2],
        kernel: [usize; 2],
        strides: [usize; 2],
        dilations: [usize; 2],
        pads: [usize; 4],
        group: usize,
        out_channels: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
        act: Vec<Unary>,
    },
    MaxPool(Pool),
    AveragePool {
        pool: Pool,
        count_include_pad: bool,
    },
    GlobalAveragePool,
    Gemm {
        rows: usize,
        columns: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
    },
    /// Elementwise on two inputs that broadcast, then `act`.
    Binary {
        op: Arithmetic,
        act: Vec<Unary>,
    },
    Unary(Vec<Unary>),
    /// Input 1 where the condition, input 0, is not 0, and input 2 elsewhere; all three broadcast.
    Where,
    /// Booleans, of two inputs that broadcast.
    Compare(Comparison),
    Not,
    Concat {
        axis: i64,
    },
    Softmax {
        axis: i64,
        /// Before opset 13 the dimensions from the axis on are one line.
        to_end: bool,
        /// LogSoftmax.
        log: bool,
    },
    /// ArgMax and ArgMin.
    Arg {
        axis: i64,
        largest: bool,
        /// Of equal ones the last, instead of the first.
        last: bool,
        keep: bool,
    },
    MatMul,
    /// As the file gives it, until the shape pass makes it a `Product` or a `View`.
    Einsum {
        equation: String,
    },
    /// The sum, over the dimensions `sums`, of the product of the inputs. Each is read through its
    /// view of the output's dimensions and then those.
    Product {
        views: Vec<View>,
        sums: Vec<usize>,
    },
    /// As the file gives it, until the shape pass makes it a `Block` or an `Identity`.
    Reduce {
        reduction: Reduction,
        /// The attribute, before opset 18; from it on, input 1.
        axes: Option<Vec<i64>>,
        keep: bool,
        /// Without axes the input is left as it is, instead of reducing every one.
        noop: bool,
    },
    /// The reduction over `axes`, in ascending order and not empty.
    Block {
        reduction: Reduction,
        axes: Vec<usize>,
    },
    BatchNormalization {
        scale: Vec<f32>,
        bias: Vec<f32>,
        mean: Vec<f32>,
        variance: Vec<f32>,
        epsilon: f32,
    },
    Reshape {
        /// A 0 in the target is then a size of zero, not a copy of the input's.
        allowzero: bool,
    },
    Flatten {
        axis: i64,
    },
    Identity,
    /// The dimensions from `start` to `end`; negative ones count from the last.
    Shape {
        start: i64,
        end: Option<i64>,
    },
    /// As the file gives it, until the shape pass makes it a `View` or a `Pick`.
    Gather {
        axis: i64,
    },
    /// The slices of input 0 along `axis` that the integers of input 1 say.
    Pick {
        axis: usize,
    },
    Transpose {
        perm: Option<Vec<i64>>,
    },
    /// Before opset 10 the numbers are attributes; from it on, inputs 1 to 4.
    Slice {
        given: Option<SliceAttrs>,
    },
    /// One of the `parts` outputs. `uneven` (opset 18): the last part may be smaller.
    Split {
        axis: i64,
        part: usize,
        parts: usize,
        /// Of every part, shared by the nodes of one Split: there can be very many.
        sizes: Option<Arc<[i64]>>,
        uneven: bool,
        /// Where each part begins, and the end of the last: computed by the shape pass at the
        /// first of the nodes of one Split, which share it.
        offsets: Arc<OnceLock<Vec<usize>>>,
    },
    Expand,
    /// As the file gives it, until the shape pass makes it a `Padded` or an `Identity`. Before
    /// opset 11 the pads and the value are attributes; from it on, inputs 1 and 2.
    Pad {
        fill: Fill,
        pads: Option<Vec<i64>>,
    },
    /// `begins` is how many positions are added before each axis; those after it are what else
    /// the output has more.
    Padded {
        fill: Fill,
        begins: Vec<usize>,
    },
    /// To an ONNX element type. The shape pass makes it a `Convert` or an `Identity`.
    Cast {
        to: i32,
    },
    /// From floats to integers, or back.
    Convert {
        to: Element,
    },
    /// The numbers from input 0 to before input 1, in steps of input 2.
    Range,
    /// A tensor of the shape in input 0 filled with `value`, one element.
    ConstantOfShape {
        value: Data,
    },
    /// Ones where the column is the row plus `offset`, in the shape of the input. The type is
    /// `to`, an ONNX element type, or the input's.
    EyeLike {
        offset: i64,
        to: Option<i32>,
    },
    /// The axes are an attribute, or input 1 when `None`.
    Squeeze {
        axes: Option<Vec<i64>>,
    },
    Unsqueeze {
        axes: Option<Vec<i64>>,
    },
    /// The nodes of one branch take its place in the shape pass, where the condition is known.
    If {
        then_branch: Branch,
        else_branch: Branch,
    },
    /// The output's coordinates read the input through this.
    View(View),
    /// As the file gives it, until the shape pass makes it a `Sample` or an `Identity`. The
    /// scales or sizes are inputs 2 and 3.
    Resize {
        interpolation: Interpolation,
        coordinates: Coordinates,
        /// What the scales or sizes are for, instead of every axis.
        axes: Option<Vec<i64>>,
    },
    /// A Resize of H and W through the tables of the positions it reads.
    Sample {
        rows: Taps,
        columns: Taps,
        /// Between two positions of each axis, instead of one.
        linear: bool,
    },
}

/// One graph of an If. Its values are among those of the graph around it.
pub(crate) struct Branch {
    pub nodes: Vec<Node>,
    /// What the outputs of the If are, in order.
    pub outputs: Vec<ValueId>,
}

pub(crate) struct SliceAttrs {
    pub starts: Vec<i64>,
    pub ends: Vec<i64>,
    pub axes: Option<Vec<i64>>,
}

pub(crate) struct Node {
    pub name: String,
    pub op: Op,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    /// The place of the file's node it comes from, among those of its graph.
    pub source: usize,
    pub kinds: Kinds,
}

/// What the file's operator takes, where the nodes it became would take more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kinds {
    /// The operator of the node says it all.
    Any,
    /// No booleans: Max and Min.
    Numbers,
    /// Sum and Mean.
    Floats,
}

pub(crate) struct Graph {
    pub values: Vec<Value>,
    pub nodes: Vec<Node>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    /// What the file says each output holds, if it does.
    pub declared: Vec<Option<Element>>,
    /// The `source` of the node a pass is at: that of its error, if it fails.
    pub at: Cell<Option<usize>>,
}

impl Graph {
    /// What the buffer of this value holds; `None` for constants that no kernel reads.
    pub(crate) fn element(&self, value: ValueId) -> Option<Element> {
        match &self.values[value].data {
            Some(Data::F32(_)) if self.values[value].element == Element::Mask => {
                Some(Element::Mask)
            }
            Some(Data::F32(_)) => Some(Element::F32),
            Some(Data::I64(_)) => Some(Element::I32),
            Some(Data::U64(_) | Data::Bool(_)) => None,
            None => Some(self.values[value].element),
        }
    }

    pub(crate) fn shape(&self, value: ValueId) -> &[usize] {
        self.values[value]
            .shape
            .as_deref()
            .expect("shapes are inferred before they are read")
    }
}

/// The operator sets whose definitions of the operators below were compared with what `lower`
/// reads: every change between the two is handled, refused, or only adds element types. To
/// raise the last one, read what changed in the operators' definitions.
pub(super) const OLDEST_OPSET: i64 = 7;
pub(super) const NEWEST_OPSET: i64 = 29;

pub(super) const SUPPORTED: &[&str] = &[
    "Conv",
    "ConvTranspose",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "Gemm",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Relu",
    "Clip",
    "Sigmoid",
    "HardSigmoid",
    "HardSwish",
    "LeakyRelu",
    "Elu",
    "Tanh",
    "Sqrt",
    "Exp",
    "Log",
    "Erf",
    "Reciprocal",
    "Softplus",
    "Abs",
    "Neg",
    "Sign",
    "Ceil",
    "Floor",
    "Round",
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
    "Expm1",
    "Log1p",
    "Selu",
    "Celu",
    "Gelu",
    "Mish",
    "Swish",
    "Softsign",
    "ThresholdedRelu",
    "Shrink",
    "Max",
    "Min",
    "Sum",
    "Mean",
    "PRelu",
    "Where",
    "Equal",
    "Less",
    "LessOrEqual",
    "Greater",
    "GreaterOrEqual",
    "And",
    "Or",
    "Xor",
    "Not",
    "Concat",
    "Softmax",
    "MatMul",
    "Einsum",
    "LogSoftmax",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "ReduceSum",
    "ReduceProd",
    "ReduceL1",
    "ReduceL2",
    "ReduceSumSquare",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ArgMax",
    "ArgMin",
    "BatchNormalization",
    "Reshape",
    "Flatten",
    "Dropout",
    "Identity",
    "Shape",
    "Gather",
    "Unsqueeze",
    "Transpose",
    "Slice",
    "Split",
    "Expand",
    "Pad",
    "Squeeze",
    "Cast",
    "Range",
    "ConstantOfShape",
    "EyeLike",
    "Resize",
    "If",
    "Constant",
];

struct Attrs<'n, 'a>(&'n NodeProto<'a>);

impl<'n, 'a> Attrs<'n, 'a> {
    /// The attribute of this name. One the file gives another type is an error: its value would
    /// be in a field we do not read, and what we read a default.
    fn find(&self, name: &str, kind: AttributeType) -> Result<Option<&'n AttributeProto<'a>>> {
        let found = self.0.attributes.iter().find(|a| a.name == name);
        match found {
            Some(a) if a.kind != 0 && a.kind != kind as i32 => Err(invalid(
                self.0,
                format!(
                    "attribute {name} is of type {}, not {} ({kind:?})",
                    a.kind, kind as i32
                ),
            )),
            _ => Ok(found),
        }
    }
    fn int(&self, name: &str, default: i64) -> Result<i64> {
        Ok(self
            .find(name, AttributeType::Int)?
            .map_or(default, |a| a.i))
    }
    fn float(&self, name: &str, default: f32) -> Result<f32> {
        Ok(self
            .find(name, AttributeType::Float)?
            .map_or(default, |a| a.f))
    }
    fn ints(&self, name: &str) -> Result<Option<&'n [i64]>> {
        Ok(self
            .find(name, AttributeType::Ints)?
            .map(|a| a.ints.as_slice()))
    }
    fn text(&self, name: &str, default: &'a str) -> Result<&'a str> {
        match self.find(name, AttributeType::String)? {
            Some(a) => std::str::from_utf8(a.s)
                .map_err(|_| invalid(self.0, format!("attribute {name} is not UTF-8"))),
            None => Ok(default),
        }
    }
}

fn invalid(node: &NodeProto, what: impl std::fmt::Display) -> Error {
    Error::Value(format!(
        "ONNX node {:?} ({}): {what}",
        node.name, node.op_type
    ))
}

/// Whether the axes of a reduction are an input, and no attribute: from operator set 18 on, and 13
/// for ReduceSum.
pub(super) fn axes_are_an_input(op: &str, opset: i64) -> bool {
    opset >= if op == "ReduceSum" { 13 } else { 18 }
}

/// Refuses more inputs than the operator, in the model's operator set, takes, and the attributes
/// it does not have yet or no longer: they would be honoured, or dropped, without a word. An
/// attribute that is not listed here is not refused, whatever the operator: exporters add
/// harmless ones.
pub(super) fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
    let reduces = node.op_type.starts_with("Reduce");
    let most = match node.op_type {
        "Slice" if opset < 10 => 1,
        "Pad" if opset < 11 => 1,
        "Pad" if opset < 18 => 3,
        "Pad" => 4,
        "Slice" => 5,
        "Split" | "Squeeze" | "Unsqueeze" if opset < 13 => 1,
        "Split" | "Squeeze" | "Unsqueeze" | "Expand" | "Gather" => 2,
        "Conv" | "ConvTranspose" | "Range" | "Where" => 3,
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "Equal" | "MatMul" | "Reshape" => 2,
        "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" | "And" | "Or" | "Xor" => 2,
        "BitShift" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "CastLike" | "PRelu" => 2,
        "CumSum" | "CumProd" => 2,
        "GatherElements" | "GatherND" | "Compress" => 2,
        "Trilu" | "Tile" | "ReverseSequence" | "CenterCropPad" => 2,
        "Upsample" if opset >= 9 => 2,
        "TopK" if opset >= 10 => 2,
        "OneHot" | "ScatterElements" | "Scatter" | "ScatterND" | "TensorScatter" => 3,
        op if reduces && axes_are_an_input(op, opset) => 2,
        "Gemm" => 3,
        "NegativeLogLikelihoodLoss" | "SoftmaxCrossEntropyLoss" => 3,
        "AffineGrid" | "GeGLU" | "SwiGLU" => 2,
        "LinearAttention" => 6,
        "CausalConvWithState" | "GroupedMatMul" => 4,
        "LayerNormalization" | "InstanceNormalization" | "GroupNormalization" => 3,
        "RMSNormalization" => 2,
        "RotaryEmbedding" => 4,
        "Attention" if opset < 24 => 6,
        "Attention" => 7,
        "Clip" if opset >= 11 => 3,
        "Dropout" if opset >= 12 => 3,
        "Resize" => 4,
        "BatchNormalization" => 5,
        "Constant" => 0,
        "Concat" | "Max" | "Min" | "Sum" | "Mean" | "Einsum" => usize::MAX,
        "Loop" | "Scan" | "SequenceMap" => usize::MAX,
        _ => 1,
    };
    if node.inputs.len() > most {
        return Err(invalid(
            node,
            format!("{} inputs, takes at most {most}", node.inputs.len()),
        ));
    }
    // In no operator set: it is ConvTranspose's, whose lowering we share.
    if node.op_type == "Conv" && node.attributes.iter().any(|a| a.name == "output_padding") {
        return Err(invalid(node, "Conv has no attribute output_padding"));
    }
    // Lists that became inputs, and attributes that came later.
    let absent: &[&str] = match node.op_type {
        "Slice" if opset >= 10 => &["starts", "ends", "axes"],
        "Clip" if opset >= 11 => &["min", "max"],
        "Pad" if opset >= 11 => &["pads", "value"],
        "Split" if opset >= 18 => &["split"],
        "Split" if opset >= 13 => &["split", "num_outputs"],
        "Split" => &["num_outputs"],
        "Squeeze" | "Unsqueeze" if opset >= 13 => &["axes"],
        op if reduces && axes_are_an_input(op, opset) => &["axes"],
        _ if reduces => &["noop_with_empty_axes"],
        "ArgMax" | "ArgMin" if opset < 12 => &["select_last_index"],
        // Attributes of CumSum that this one never had.
        "LogCumSumExp" => &["exclusive", "reverse"],
        "GatherND" if opset < 12 => &["batch_dims"],
        "DepthToSpace" if opset < 11 => &["mode"],
        "SpaceToDepth" if opset < 28 => &["mode"],
        "Upsample" if opset >= 9 => &["scales"],
        "TopK" if opset < 10 => &["largest", "sorted"],
        "TopK" if opset < 11 => &["k", "largest", "sorted"],
        "TopK" => &["k"],
        "Scatter" => &["reduction"],
        "Scan" if opset < 9 => &[
            "scan_input_axes",
            "scan_input_directions",
            "scan_output_axes",
            "scan_output_directions",
        ],
        "Scan" => &["directions"],
        "GroupNormalization" if opset < 21 => &["stash_type"],
        "MeanVarianceNormalization" if opset < 29 => &["epsilon"],
        "Attention" if opset < 25 => &["left_window_size", "right_window_size"],
        "HammingWindow" if opset < 29 => &["alpha", "beta"],
        "LinearAttention" if opset < 29 => &["v_num_heads"],
        "ScatterElements" | "ScatterND" if opset < 16 => &["reduction"],
        "Shape" if opset < 15 => &["start", "end"],
        "Reshape" if opset < 14 => &["allowzero"],
        "Cast" | "CastLike" if opset < 19 => &["saturate", "round_mode"],
        "Cast" | "CastLike" if opset < 24 => &["round_mode"],
        "Resize" if opset < 18 => &["axes", "antialias", "keep_aspect_ratio_policy"],
        _ => &[],
    };
    if let Some(a) = node.attributes.iter().find(|a| absent.contains(&a.name)) {
        return Err(invalid(
            node,
            format!("operator set {opset} has no attribute {}", a.name),
        ));
    }
    Ok(())
}

/// A kernel, stride or dilation pair: zero would divide by zero or never advance. That of a
/// `line` has one number, for W.
fn pair(
    node: &NodeProto,
    values: Option<&[i64]>,
    default: usize,
    line: bool,
) -> Result<[usize; 2]> {
    match values {
        None => Ok([default; 2]),
        Some([b]) if line => Ok([1, positive(node, *b, "a kernel, stride or dilation")?]),
        Some([a, b]) if !line => Ok([
            positive(node, *a, "a kernel, stride or dilation")?,
            positive(node, *b, "a kernel, stride or dilation")?,
        ]),
        Some(other) => Err(invalid(
            node,
            format!(
                "a kernel, strides or dilations of {other:?} for {} dimensions",
                if line { 1 } else { 2 }
            ),
        )),
    }
}

/// The mode and the coordinate rule of a Resize, refusing what we do not implement.
fn resize(node: &NodeProto, attrs: &Attrs, opset: i64) -> Result<Op> {
    let unsupported =
        |what: String| Error::Unsupported(format!("ONNX node {:?}: Resize {what}", node.name));
    // Operator set 10 has other inputs, and before it there is no Resize.
    if opset == 10 {
        return Err(unsupported("of operator set 10".to_string()));
    }
    if opset < 10 {
        return Err(invalid(node, format!("operator set {opset} has no Resize")));
    }
    // Until operator set 13 roi and scales cannot be left out, only given as empty.
    if opset < 13 && node.inputs.len() < 3 {
        return Err(invalid(
            node,
            format!("{} inputs, needs at least 3", node.inputs.len()),
        ));
    }
    let unknown = |name: &str, value: &str| invalid(node, format!("unknown {name} {value:?}"));
    let nearest = match attrs.text("nearest_mode", "round_prefer_floor")? {
        "round_prefer_floor" => Interpolation::RoundPreferFloor,
        "round_prefer_ceil" => Interpolation::RoundPreferCeil,
        "floor" => Interpolation::Floor,
        "ceil" => Interpolation::Ceil,
        other => return Err(unknown("nearest_mode", other)),
    };
    let interpolation = match attrs.text("mode", "nearest")? {
        "nearest" => nearest,
        "linear" => Interpolation::Linear,
        "cubic" => return Err(unsupported("with mode cubic".to_string())),
        other => return Err(unknown("mode", other)),
    };
    let coordinates = match attrs.text("coordinate_transformation_mode", "half_pixel")? {
        "half_pixel" => Coordinates::HalfPixel,
        "half_pixel_symmetric" if opset >= 19 => Coordinates::HalfPixelSymmetric,
        "pytorch_half_pixel" => Coordinates::PytorchHalfPixel,
        "align_corners" => Coordinates::AlignCorners,
        "asymmetric" => Coordinates::Asymmetric,
        other @ ("tf_crop_and_resize" | "tf_half_pixel_for_nn") => {
            return Err(unsupported(format!(
                "with coordinate_transformation_mode {other}"
            )));
        }
        other => return Err(unknown("coordinate_transformation_mode", other)),
    };
    for name in ["antialias", "exclude_outside"] {
        let value = attrs.int(name, 0)?;
        if value != 0 {
            return Err(unsupported(format!("with {name} {value}")));
        }
    }
    match attrs.text("keep_aspect_ratio_policy", "stretch")? {
        "stretch" => {}
        other @ ("not_larger" | "not_smaller") => {
            return Err(unsupported(format!(
                "with keep_aspect_ratio_policy {other}"
            )));
        }
        other => return Err(unknown("keep_aspect_ratio_policy", other)),
    }
    Ok(Op::Resize {
        interpolation,
        coordinates,
        axes: attrs.ints("axes")?.map(<[i64]>::to_vec),
    })
}

/// `auto_pad` is written by exporters as `NOTSET` (use `pads`); the others compute padding from the shapes.
fn pads(node: &NodeProto, attrs: &Attrs, line: bool) -> Result<[usize; 4]> {
    if let Some(auto) = attrs
        .find("auto_pad", AttributeType::String)?
        .filter(|a| a.s != b"NOTSET")
    {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: auto_pad {:?}",
            node.name,
            String::from_utf8_lossy(auto.s)
        )));
    }
    match attrs.ints("pads")? {
        None => Ok([0; 4]),
        Some(all) => {
            let pad =
                |p: i64| usize::try_from(p).map_err(|_| invalid(node, format!("pads {all:?}")));
            match *all {
                [l, r] if line => Ok([0, pad(l)?, 0, pad(r)?]),
                [t, l, b, r] if !line => Ok([pad(t)?, pad(l)?, pad(b)?, pad(r)?]),
                _ => Err(invalid(node, format!("pads {all:?}"))),
            }
        }
    }
}

/// The weights of a ConvTranspose, `[in][out / group]` in the file, in the order of a Conv's,
/// `[out][in / group]`, with the number of output channels.
fn by_output(
    node: &NodeProto,
    given: &[f32],
    [in_channels, per_group_out]: [usize; 2],
    group: usize,
) -> Result<(usize, Vec<f32>)> {
    if in_channels % group != 0 {
        return Err(invalid(
            node,
            format!("{in_channels} input channels in {group} groups"),
        ));
    }
    let out_channels = per_group_out
        .checked_mul(group)
        .ok_or_else(|| invalid(node, "too many channels"))?;
    let per_group_in = in_channels / group;
    // No size is 0 (`weight_shape`), and the data holds all of them.
    let taps = given.len() / (in_channels * per_group_out);
    let mut weights = Vec::with_capacity(given.len());
    for out in 0..out_channels {
        for input in 0..per_group_in {
            let row = out / per_group_out * per_group_in + input;
            let first = (row * per_group_out + out % per_group_out) * taps;
            weights.extend_from_slice(&given[first..first + taps]);
        }
    }
    Ok((out_channels, weights))
}

/// Rows and columns a ConvTranspose adds at the end: fewer than a step of the stride or the
/// dilation.
fn output_padding(
    node: &NodeProto,
    given: &[i64],
    strides: [usize; 2],
    dilations: [usize; 2],
) -> Result<[usize; 2]> {
    let below = |value: i64, axis: usize| {
        usize::try_from(value)
            .ok()
            .filter(|v| *v < strides[axis].max(dilations[axis]))
    };
    match *given {
        [h, w] => below(h, 0).zip(below(w, 1)).map(|(h, w)| [h, w]),
        _ => None,
    }
    .ok_or_else(|| {
        invalid(
            node,
            format!(
                "output_padding {given:?} with strides {strides:?} and dilations {dilations:?}"
            ),
        )
    })
}

fn pool(node: &NodeProto, attrs: &Attrs) -> Result<Pool> {
    let kernel = attrs
        .ints("kernel_shape")?
        .ok_or_else(|| invalid(node, "no kernel_shape"))?;
    if !matches!(kernel.len(), 0 | 2) {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: only 2D pools, the kernel is {kernel:?}",
            node.name
        )));
    }
    if attrs
        .ints("dilations")?
        .is_some_and(|d| d.iter().any(|d| *d != 1))
    {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: pooling with dilations",
            node.name
        )));
    }
    Ok(Pool {
        kernel: pair(node, Some(kernel), 1, false)?,
        strides: pair(node, attrs.ints("strides")?, 1, false)?,
        pads: pads(node, attrs, false)?,
        ceil: attrs.int("ceil_mode", 0)? != 0,
    })
}

/// The elements of a tensor of the file, of the types constants are kept in.
fn data_of(tensor: &proto::TensorProto, name: &str) -> Result<Data> {
    if tensor.external {
        return Err(Error::Unsupported(format!(
            "ONNX tensor {name:?}: weights in external data files"
        )));
    }
    // Reading the data checks the dimensions against the number of elements.
    Ok(match tensor.data_type {
        proto::FLOAT => Data::F32(tensor.f32s()?),
        proto::BOOL => Data::Bool(tensor.bools()?),
        proto::INT32 | proto::INT64 => Data::I64(tensor.i64s()?),
        proto::UINT32 | proto::UINT64 => Data::U64(tensor.u64s()?),
        other => {
            return Err(Error::Unsupported(format!(
                "ONNX tensor {name:?}: element type {} (float, bool and the integers of 32 and 64 bits are supported)",
                ElementType::from_onnx(other)
            )));
        }
    })
}

/// The weights that the nodes of a model may take: this many times the floats of its constants,
/// and `MORE_TAKEN` more. Every node has a copy of its own, so without a limit a small file of
/// many nodes on one constant fills the memory. A detector's head shared by its five levels
/// stays below it.
const MOST_TAKEN: usize = 4;
const MORE_TAKEN: usize = 1 << 22;

/// The values of a graph under construction, by name.
struct Values<'r> {
    /// The names that a node or an output reads.
    read: HashSet<&'r str>,
    values: Vec<Value>,
    ids: HashMap<String, ValueId>,
    /// The floats that `floats` has given so far, and the most it may.
    taken: Cell<usize>,
    most_taken: usize,
}

impl Values<'_> {
    fn id_of(&mut self, name: &str) -> ValueId {
        if let Some(id) = self.ids.get(name) {
            return *id;
        }
        self.values.push(Value {
            name: name.to_string(),
            declared: None,
            shape: None,
            data: None,
            element: Element::F32,
            part: false,
        });
        self.ids.insert(name.to_string(), self.values.len() - 1);
        self.values.len() - 1
    }

    /// A value between the nodes that one of the file becomes: no name leads to it.
    fn unnamed(&mut self, node: &str) -> ValueId {
        self.values.push(Value {
            name: format!("{node} (a part)"),
            declared: None,
            shape: None,
            data: None,
            element: Element::F32,
            part: true,
        });
        self.values.len() - 1
    }

    fn constant(&mut self, tensor: &proto::TensorProto, name: &str) -> Result<()> {
        few_dimensions(tensor.dims.len(), || format!("ONNX tensor {name:?}"))?;
        // Known to fit when converted below: reading the data checks the dimensions.
        let data = data_of(tensor, name)?;
        let id = self.id_of(name);
        let dims = tensor.dims.iter().map(|d| usize::try_from(*d));
        self.values[id].shape =
            Some(dims.collect::<std::result::Result<_, _>>().map_err(|_| {
                Error::Value(format!(
                    "ONNX tensor {name:?}: dimensions {:?}",
                    tensor.dims
                ))
            })?);
        self.values[id].data = Some(data);
        Ok(())
    }

    /// The shape of weights: a zero dimension holds no data, so the others could be any size.
    fn weight_shape(&self, id: ValueId, node: &NodeProto) -> Result<Vec<usize>> {
        let shape = self.values[id].shape.clone().unwrap_or_default();
        if shape.contains(&0) {
            return Err(invalid(node, format!("weights are {shape:?}")));
        }
        Ok(shape)
    }

    fn floats(&self, id: ValueId, node: &NodeProto, what: &str) -> Result<Vec<f32>> {
        let Some(Data::F32(data)) = &self.values[id].data else {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?} ({}): {what} that is not a constant",
                node.name, node.op_type
            )));
        };
        let taken = self.taken.get().saturating_add(data.len());
        if taken > self.most_taken {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?} ({}): the weights of the nodes up to it are {taken} values, at most {} are taken from these constants",
                node.name, node.op_type, self.most_taken
            )));
        }
        self.taken.set(taken);
        Ok(data.clone())
    }
}

/// The attribute that gives a Constant its value: it has exactly one.
fn value_of<'n, 'a>(node: &'n NodeProto<'a>) -> Result<&'n AttributeProto<'a>> {
    const VALUES: [&str; 8] = [
        "value",
        "sparse_value",
        "value_float",
        "value_floats",
        "value_int",
        "value_ints",
        "value_string",
        "value_strings",
    ];
    let given = || (node.attributes.iter()).filter(|a| VALUES.contains(&a.name));
    match (given().next(), given().count()) {
        (Some(attribute), 1) => Ok(attribute),
        (_, count) => Err(invalid(node, format!("{count} values, needs one"))),
    }
}

/// A Constant given as numbers, and not as a tensor: since operator set 12.
fn listed_constant(
    node: &NodeProto,
    attribute: &AttributeProto,
    opset: i64,
) -> Result<Option<(Vec<usize>, Data)>> {
    let (kind, shape, data) = match attribute.name {
        "value_float" => (AttributeType::Float, vec![], Data::F32(vec![attribute.f])),
        "value_floats" => (
            AttributeType::Floats,
            vec![attribute.floats.len()],
            Data::F32(attribute.floats.clone()),
        ),
        "value_int" => (AttributeType::Int, vec![], Data::I64(vec![attribute.i])),
        "value_ints" => (
            AttributeType::Ints,
            vec![attribute.ints.len()],
            Data::I64(attribute.ints.clone()),
        ),
        _ => return Ok(None),
    };
    if opset < 12 {
        return Err(invalid(
            node,
            format!("operator set {opset} has no attribute {}", attribute.name),
        ));
    }
    // Refuses an attribute that the file gives another type.
    Attrs(node).find(attribute.name, kind)?;
    Ok(Some((shape, data)))
}

/// Whether `constant` can hold a tensor of this type.
fn is_readable(data_type: i32) -> bool {
    matches!(
        data_type,
        proto::FLOAT | proto::BOOL | proto::INT32 | proto::INT64 | proto::UINT32 | proto::UINT64
    )
}

fn no_buffer(value: &proto::ValueInfoProto, what: &str) -> Error {
    Error::Unsupported(format!(
        "ONNX {what} {:?}: element type {} ({what}s of float, int32 and int64 are supported)",
        value.name,
        ElementType::from_onnx(value.elem_type)
    ))
}

/// The most dimensions a tensor may have. Every value of the graph has its shape, so without a
/// limit a small file of many nodes on one tensor of very many dimensions fills the memory.
pub(crate) const MOST_DIMENSIONS: usize = 32;

/// Refuses a shape of more than `MOST_DIMENSIONS`; `what` names the tensor.
pub(crate) fn few_dimensions(rank: usize, what: impl FnOnce() -> String) -> Result<()> {
    if rank > MOST_DIMENSIONS {
        return Err(Error::Unsupported(format!(
            "{}: {rank} dimensions, at most {MOST_DIMENSIONS} are supported",
            what()
        )));
    }
    Ok(())
}

/// The name a node goes by after lowering. A long one is cut: repeated for each part of a Split
/// or a Concat of very many it would fill the memory.
fn short_name(name: &str) -> String {
    const LONGEST: usize = 200;
    let short: String = name.chars().take(LONGEST).collect();
    let cut = if short.len() < name.len() { "..." } else { "" };
    format!("{short}{cut}")
}

/// A file integer that must be a positive count.
fn positive(node: &NodeProto, value: i64, what: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|v| *v > 0)
        .ok_or_else(|| invalid(node, format!("{what} is {value}")))
}

/// The floats that these values hold.
fn float_count(values: &[Value]) -> usize {
    let counts = values.iter().map(|value| match &value.data {
        Some(Data::F32(data)) => data.len(),
        _ => 0,
    });
    counts.sum()
}

/// The graphs of an If; none for another operator.
fn branches<'n, 'a>(node: &'n NodeProto<'a>) -> impl Iterator<Item = &'n GraphProto<'a>> {
    let graphs = node.attributes.iter().filter_map(|a| a.g.as_deref());
    graphs.filter(|_| node.op_type == "If")
}

/// Whether nothing reads this constant, whose type we do not read.
fn skipped(table: &Values, tensor: &proto::TensorProto, name: &str) -> bool {
    !is_readable(tensor.data_type) && !table.read.contains(name)
}

/// Puts the initializers of `graph` in the table. Returns their names.
fn initializers<'a>(graph: &GraphProto<'a>, table: &mut Values) -> Result<HashSet<&'a str>> {
    // The passes and the kernels take a value to have one writer.
    let mut constants = HashSet::new();
    for tensor in &graph.initializers {
        if !constants.insert(tensor.name) {
            return Err(Error::Value(format!(
                "ONNX model has two initializers named {:?}",
                tensor.name
            )));
        }
        if !skipped(table, tensor, tensor.name) {
            table.constant(tensor, tensor.name)?;
        }
    }
    Ok(constants)
}

/// Adds the outputs of the nodes to `written`, which has those of nothing else twice.
fn outputs_of<'a>(
    nodes: &[NodeProto<'a>],
    written: &mut HashSet<&'a str>,
    at: &Cell<Option<usize>>,
) -> Result<()> {
    for (source, node) in nodes.iter().enumerate() {
        at.set(Some(source));
        // The first output is the one every operator here must have, but for Split, any of
        // whose outputs may be left out; an empty name omits one.
        if node.op_type == "Split" {
            if node.outputs.iter().all(|name| name.is_empty()) {
                return Err(invalid(node, "no outputs"));
            }
        } else if node.outputs.first().is_none_or(|name| name.is_empty()) {
            return Err(invalid(node, "no first output"));
        }
        for name in node.outputs.iter().filter(|name| !name.is_empty()) {
            if !written.insert(name) {
                return Err(invalid(
                    node,
                    format!(
                        "writes {name:?}, which is already an input, a constant or the output of a node"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Puts the Constant nodes in the table: before the other nodes, whose attributes some are.
fn constant_nodes(
    nodes: &[NodeProto],
    opset: i64,
    table: &mut Values,
    at: &Cell<Option<usize>>,
) -> Result<()> {
    let constants = nodes.iter().enumerate();
    for (source, node) in constants.filter(|(_, n)| n.op_type == "Constant") {
        at.set(Some(source));
        check_form(node, opset)?;
        let given = value_of(node)?;
        if let Some((shape, data)) = listed_constant(node, given, opset)? {
            let id = table.id_of(node.outputs[0]);
            table.values[id].shape = Some(shape);
            table.values[id].data = Some(data);
            continue;
        }
        let value = Attrs(node).find("value", AttributeType::Tensor)?;
        let value = value.ok_or_else(|| {
            Error::Unsupported(format!(
                "ONNX node {:?}: a Constant given by {} (only by a tensor or numbers)",
                node.name, given.name
            ))
        })?;
        let tensor = value.t.as_ref();
        let tensor = tensor.ok_or_else(|| invalid(node, "value holds no tensor"))?;
        if !skipped(table, tensor, node.outputs[0]) {
            table.constant(tensor, node.outputs[0])?;
        }
    }
    Ok(())
}

fn unsupported_call(node: &NodeProto) -> Error {
    Error::Unsupported(format!(
        "ONNX node {:?} ({}): it calls a function of the model, which needs a `Runner`",
        node.name, node.op_type
    ))
}

/// The error that lists, for each operator we do not have and its version, the nodes of it.
pub(super) fn not_supported(missing: &BTreeMap<(String, i64), Vec<&str>>) -> Error {
    let list: Vec<String> = missing
        .iter()
        .map(|((op, opset), nodes)| format!("{op} (opset {opset}; nodes {})", nodes.join(", ")))
        .collect();
    Error::Unsupported(format!("ONNX operators not supported: {}", list.join("; ")))
}

pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
    lower_at(model, &Cell::new(None))
}

/// `lower`, which leaves in `at` the place of the node it fails on.
pub(crate) fn lower_at(model: &ModelProto, at: &Cell<Option<usize>>) -> Result<Graph> {
    let opset = model.opset;
    if opset < OLDEST_OPSET {
        return Err(Error::Unsupported(format!(
            "ONNX operator set {opset}: {OLDEST_OPSET} is the oldest supported"
        )));
    }
    if opset > NEWEST_OPSET {
        return Err(Error::Unsupported(format!(
            "ONNX operator set {opset}: {NEWEST_OPSET} is the newest supported"
        )));
    }
    let mut unsupported: BTreeMap<(String, i64), Vec<&str>> = BTreeMap::new();
    let nodes = &model.graph.nodes;
    let inner = || nodes.iter().flat_map(branches);
    // Before the operators are looked up: a function can have the name of one.
    let functions: HashSet<_> = model.functions.iter().map(|f| f.id()).collect();
    let mut all = nodes.iter().chain(inner().flat_map(|g| &g.nodes));
    if let Some(node) = all.find(|node| functions.contains(&node.calls())) {
        return Err(unsupported_call(node));
    }
    // Only functions have overloads.
    let lacking = |node: &NodeProto| {
        !SUPPORTED.contains(&node.op_type)
            || !proto::is_default(node.domain)
            || !node.overload.is_empty()
    };
    for node in nodes.iter().chain(inner().flat_map(|g| &g.nodes)) {
        if lacking(node) {
            let nodes = unsupported.entry(model.operator(node)).or_default();
            nodes.push(&node.name);
        }
    }
    // The place of the first node `such` picks, or of the If whose branch has it.
    let place = |such: &dyn Fn(&NodeProto) -> bool| {
        nodes
            .iter()
            .position(|node| such(node) || branches(node).flat_map(|g| &g.nodes).any(such))
    };
    if unsupported.contains_key(&("NonMaxSuppression".to_string(), opset)) {
        at.set(place(&|node| {
            node.op_type == "NonMaxSuppression" && proto::is_default(node.domain)
        }));
        return Err(Error::Unsupported(
            "ONNX operator NonMaxSuppression: export the model without it and run that step on the CPU".into(),
        ));
    }
    if !unsupported.is_empty() {
        at.set(place(&lacking));
        return Err(not_supported(&unsupported));
    }

    // A constant of a type we do not read only matters if something reads it.
    let read = (nodes.iter().chain(inner().flat_map(|g| &g.nodes)))
        .flat_map(|n| n.inputs.iter().copied())
        .chain(model.graph.outputs.iter().map(|o| o.name))
        .chain(inner().flat_map(|g| g.outputs.iter().map(|o| o.name)));
    let mut table = Values {
        read: read.collect(),
        values: Vec::new(),
        ids: HashMap::new(),
        taken: Cell::new(0),
        most_taken: 0,
    };
    let constants = initializers(&model.graph, &mut table)?;
    let mut written = constants.clone();
    let mut inputs = Vec::new();
    for input in &model.graph.inputs {
        // Files of IR version 3 and older list the initializers among the inputs.
        if constants.contains(input.name) {
            continue;
        }
        let element = match input.elem_type {
            proto::BOOL if model.masks => Some(Element::Mask),
            other => Element::from_onnx(other),
        };
        let element = element.ok_or_else(|| no_buffer(input, "input"))?;
        if !written.insert(input.name) {
            return Err(Error::Value(format!(
                "ONNX model has two inputs named {:?}",
                input.name
            )));
        }
        let id = table.id_of(input.name);
        table.values[id].declared = super::info(input).shape;
        table.values[id].element = element;
        inputs.push(id);
    }

    let mut declared = Vec::new();
    for output in &model.graph.outputs {
        // The file may leave the type out: the shape pass finds it.
        let element = Element::from_onnx(output.elem_type);
        if element.is_none() && output.elem_type != 0 {
            return Err(no_buffer(output, "output"));
        }
        declared.push(element);
    }

    outputs_of(nodes, &mut written, at)?;
    constant_nodes(nodes, opset, &mut table, at)?;
    let floats = float_count(&table.values);
    table.most_taken = floats.saturating_mul(MOST_TAKEN).saturating_add(MORE_TAKEN);

    let nodes = lower_nodes(nodes, opset, &mut table, at)?;
    at.set(None);
    let outputs = model
        .graph
        .outputs
        .iter()
        .map(|o| table.id_of(o.name))
        .collect();
    Ok(Graph {
        values: table.values,
        nodes,
        inputs,
        outputs,
        declared,
        at: Cell::new(None),
    })
}

/// An If with the nodes of its two graphs, which can read the values around them.
fn conditional(node: &NodeProto, opset: i64, table: &mut Values, source: usize) -> Result<Node> {
    let condition = match node.inputs[..] {
        [name] if !name.is_empty() => table.id_of(name),
        _ => return Err(invalid(node, "no condition")),
    };
    let mut branch = |name: &str| -> Result<Branch> {
        let graph = Attrs(node).find(name, AttributeType::Graph)?;
        let graph = graph.and_then(|a| a.g.as_deref());
        let graph = graph.ok_or_else(|| invalid(node, format!("no {name}")))?;
        if graph.outputs.len() != node.outputs.len() {
            return Err(invalid(
                node,
                format!(
                    "{name} has {} outputs, the node {}",
                    graph.outputs.len(),
                    node.outputs.len()
                ),
            ));
        }
        if graph.nodes.iter().any(|inner| inner.op_type == "If") {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?}: an If inside {name}",
                node.name
            )));
        }
        // Its own names are not seen outside it: the other branch may have the same ones.
        let mut own: HashSet<&str> = graph.initializers.iter().map(|t| t.name).collect();
        // What fails in a branch is about its If, which `at` already holds.
        let inside = Cell::new(None);
        outputs_of(&graph.nodes, &mut own, &inside)?;
        if let Some(name) = own.iter().find(|name| table.ids.contains_key(**name)) {
            return Err(invalid(
                node,
                format!("{name:?} is a value of the graph around it too"),
            ));
        }
        let before = table.values.len();
        initializers(graph, table)?;
        constant_nodes(&graph.nodes, opset, table, &inside)?;
        // The branch's constants are part of the file, as those around it.
        let more = float_count(&table.values[before..]).saturating_mul(MOST_TAKEN);
        table.most_taken = table.most_taken.saturating_add(more);
        let mut nodes = lower_nodes(&graph.nodes, opset, table, &inside)?;
        nodes.iter_mut().for_each(|n| n.source = source);
        let outputs = graph.outputs.iter().map(|o| table.id_of(o.name)).collect();
        for name in own {
            table.ids.remove(name);
        }
        Ok(Branch { nodes, outputs })
    };
    let op = Op::If {
        then_branch: branch("then_branch")?,
        else_branch: branch("else_branch")?,
    };
    Ok(Node {
        name: short_name(&node.name),
        op,
        inputs: vec![condition],
        outputs: node.outputs.iter().map(|name| table.id_of(name)).collect(),
        source,
        kinds: Kinds::Any,
    })
}

/// The nodes other than the Constant ones, which are in the table already.
fn lower_nodes(
    protos: &[NodeProto],
    opset: i64,
    table: &mut Values,
    at: &Cell<Option<usize>>,
) -> Result<Vec<Node>> {
    let mut nodes = Vec::new();
    let others = protos.iter().enumerate();
    for (source, node) in others.filter(|(_, n)| n.op_type != "Constant") {
        at.set(Some(source));
        check_form(node, opset)?;
        if node.op_type == "If" {
            nodes.push(conditional(node, opset, table, source)?);
            continue;
        }
        let attrs = Attrs(node);
        let all: Vec<ValueId> = node.inputs.iter().map(|name| table.id_of(name)).collect();
        let outputs: Vec<ValueId> = node.outputs.iter().map(|name| table.id_of(name)).collect();
        let values = &*table;
        let first = || {
            all.first()
                .copied()
                .map(|id| vec![id])
                .ok_or_else(|| invalid(node, "no input"))
        };
        // An omitted optional input is written as an empty name.
        let optional = |index: usize| {
            all.get(index)
                .copied()
                .filter(|_| !node.inputs[index].is_empty())
        };
        // WGSL has no literal for a value that is not finite.
        let finite = |name: &str, default: f32| {
            let value = attrs.float(name, default)?;
            if value.is_finite() {
                Ok(value)
            } else {
                Err(invalid(node, format!("{name} is {value}")))
            }
        };
        let times = |value: f32| Unary::Scalar {
            op: Arithmetic::Mul,
            value,
            reversed: false,
        };
        let (op, inputs) = match node.op_type {
            "Conv" | "ConvTranspose" => {
                let transposed = node.op_type == "ConvTranspose";
                if transposed && attrs.ints("output_shape")?.is_some() {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: ConvTranspose with output_shape",
                        node.name
                    )));
                }
                let weights_id = *all.get(1).ok_or_else(|| invalid(node, "no weights"))?;
                let weights = values.floats(weights_id, node, "weights")?;
                let shape = values.weight_shape(weights_id, node)?;
                // [out][in / group] for a Conv, [in][out / group] transposed.
                let line = shape.len() == 3;
                let (first_channels, second_channels, kh, kw) = match shape[..] {
                    [a, b, kw] => (a, b, 1, kw),
                    [a, b, kh, kw] => (a, b, kh, kw),
                    [] | [_] | [_, _] => {
                        return Err(invalid(node, format!("weights are {shape:?}")));
                    }
                    _ => {
                        return Err(Error::Unsupported(format!(
                            "ONNX node {:?}: only 1D and 2D convolutions, weights are {shape:?}",
                            node.name
                        )));
                    }
                };
                let group = positive(node, attrs.int("group", 1)?, "group")?;
                let (out_channels, weights) = if transposed {
                    by_output(node, &weights, [first_channels, second_channels], group)?
                } else {
                    (first_channels, weights)
                };
                if let Some(given) = attrs.ints("kernel_shape")?
                    && !given
                        .iter()
                        .copied()
                        .eq(shape[2..].iter().map(|d| *d as i64))
                {
                    return Err(invalid(
                        node,
                        format!("kernel_shape {given:?}, but the weights are {shape:?}"),
                    ));
                }
                let bias = match optional(2) {
                    Some(id) => values.floats(id, node, "a bias")?,
                    None => vec![0.0; out_channels],
                };
                if bias.len() != out_channels {
                    return Err(invalid(
                        node,
                        format!("{} bias values for {out_channels} channels", bias.len()),
                    ));
                }
                let strides = pair(node, attrs.ints("strides")?, 1, line)?;
                let dilations = pair(node, attrs.ints("dilations")?, 1, line)?;
                let output_padding = match attrs.ints("output_padding")? {
                    // `check_form` refuses it on a Conv.
                    Some(&[w]) if line => output_padding(node, &[0, w], strides, dilations)?,
                    Some(given) if line => {
                        return Err(invalid(node, format!("output_padding {given:?}")));
                    }
                    Some(given) => output_padding(node, given, strides, dilations)?,
                    None => [0; 2],
                };
                let op = Op::Conv {
                    transposed,
                    line,
                    output_padding,
                    kernel: [kh, kw],
                    strides,
                    dilations,
                    pads: pads(node, &attrs, line)?,
                    group,
                    out_channels,
                    weights,
                    bias,
                    act: Vec::new(),
                };
                (op, first()?)
            }
            "MaxPool" => (Op::MaxPool(pool(node, &attrs)?), first()?),
            "AveragePool" => (
                Op::AveragePool {
                    pool: pool(node, &attrs)?,
                    count_include_pad: attrs.int("count_include_pad", 0)? != 0,
                },
                first()?,
            ),
            "GlobalAveragePool" => (Op::GlobalAveragePool, first()?),
            "Gemm" => {
                if attrs.int("transA", 0)? != 0 {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: Gemm with transA",
                        node.name
                    )));
                }
                let weights_id = *all.get(1).ok_or_else(|| invalid(node, "no weights"))?;
                let given = values.floats(weights_id, node, "weights")?;
                let shape = values.weight_shape(weights_id, node)?;
                let [a, b] = shape[..] else {
                    return Err(invalid(node, format!("weights are {shape:?}")));
                };
                let alpha = attrs.float("alpha", 1.0)?;
                let transposed = attrs.int("transB", 0)? != 0;
                let (rows, columns) = if transposed { (a, b) } else { (b, a) };
                let mut weights = vec![0.0; rows * columns];
                // A few columns at a time: those of a large matrix are far apart in memory.
                for first in (0..columns).step_by(8) {
                    for row in 0..rows {
                        for column in first..columns.min(first + 8) {
                            let source = if transposed {
                                row * columns + column
                            } else {
                                column * rows + row
                            };
                            weights[row * columns + column] = given[source] * alpha;
                        }
                    }
                }
                let beta = attrs.float("beta", 1.0)?;
                // A zero beta drops the bias, whatever it holds: infinity times 0 would be NaN.
                let bias = match optional(2).filter(|_| beta != 0.0) {
                    Some(id) => {
                        // By its shape: [N, 1] is a value for each row of the batch, which the
                        // kernel does not read, though it has `rows` values when N is that.
                        let shape = values.values[id].shape.as_deref().unwrap_or_default();
                        let given = values.floats(id, node, "a bias")?;
                        match (shape, &given[..]) {
                            ([] | [1] | [1, 1], [single]) => vec![single * beta; rows],
                            ([n] | [1, n], given) if *n == rows => {
                                given.iter().map(|v| v * beta).collect()
                            }
                            _ => {
                                return Err(Error::Unsupported(format!(
                                    "ONNX node {:?}: Gemm with a bias of {shape:?} for {rows} rows",
                                    node.name
                                )));
                            }
                        }
                    }
                    None => vec![0.0; rows],
                };
                (
                    Op::Gemm {
                        rows,
                        columns,
                        weights,
                        bias,
                    },
                    first()?,
                )
            }
            "Add" | "Sub" | "Mul" | "Div" | "Pow" | "PRelu" => {
                let op = match node.op_type {
                    "PRelu" => Arithmetic::Slope,
                    "Add" => Arithmetic::Add,
                    "Sub" => Arithmetic::Sub,
                    "Mul" => Arithmetic::Mul,
                    "Div" => Arithmetic::Div,
                    _ => Arithmetic::Pow,
                };
                let act = Vec::new();
                (Op::Binary { op, act }, all.clone())
            }
            "Max" | "Min" | "Sum" | "Mean" => {
                let op = match node.op_type {
                    "Max" => Arithmetic::Max,
                    "Min" => Arithmetic::Min,
                    _ => Arithmetic::Add,
                };
                let kinds = match op {
                    Arithmetic::Add => Kinds::Floats,
                    _ => Kinds::Numbers,
                };
                // Refused before its parts are made: a model has no more dispatches anyway.
                if all.len() > MOST_KERNELS {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: {} of {} inputs, at most {MOST_KERNELS} are supported",
                        node.name,
                        node.op_type,
                        all.len()
                    )));
                }
                // One input is its own maximum, sum and mean. More than two are joined two by two.
                let mut left = first()?[0];
                let (last, others) = match all[1..].split_last() {
                    Some((last, others)) => (*last, others),
                    None => {
                        nodes.push(Node {
                            name: short_name(&node.name),
                            op: Op::Identity,
                            inputs: vec![left],
                            outputs: vec![outputs[0]],
                            source,
                            kinds,
                        });
                        continue;
                    }
                };
                let mean = node.op_type == "Mean";
                let name = short_name(&node.name);
                let mut joined = |inputs: Vec<ValueId>, output: Option<ValueId>, op: Op| {
                    let output = output.unwrap_or_else(|| table.unnamed(&name));
                    nodes.push(Node {
                        name: name.clone(),
                        op,
                        inputs,
                        outputs: vec![output],
                        source,
                        kinds,
                    });
                    output
                };
                let both = || Op::Binary {
                    op,
                    act: Vec::new(),
                };
                for right in others {
                    left = joined(vec![left, *right], None, both());
                }
                if mean {
                    let sum = joined(vec![left, last], None, both());
                    let share = Unary::Scalar {
                        op: Arithmetic::Div,
                        value: all.len() as f32,
                        reversed: false,
                    };
                    joined(vec![sum], Some(outputs[0]), Op::Unary(vec![share]));
                } else {
                    joined(vec![left, last], Some(outputs[0]), both());
                }
                continue;
            }
            "Mod" => {
                let op = match attrs.int("fmod", 0)? {
                    0 => Arithmetic::Mod,
                    1 => Arithmetic::Fmod,
                    other => return Err(invalid(node, format!("fmod is {other}"))),
                };
                let act = Vec::new();
                (Op::Binary { op, act }, all.clone())
            }
            "Where" => (Op::Where, all.clone()),
            "Equal" => (Op::Compare(Comparison::Equal), all.clone()),
            "Less" => (Op::Compare(Comparison::Less), all.clone()),
            "LessOrEqual" => (Op::Compare(Comparison::LessOrEqual), all.clone()),
            "Greater" => (Op::Compare(Comparison::Greater), all.clone()),
            "GreaterOrEqual" => (Op::Compare(Comparison::GreaterOrEqual), all.clone()),
            "And" => (Op::Compare(Comparison::And), all.clone()),
            "Or" => (Op::Compare(Comparison::Or), all.clone()),
            "Xor" => (Op::Compare(Comparison::Xor), all.clone()),
            "Not" => (Op::Not, first()?),
            "Sigmoid" => (Op::Unary(vec![Unary::Sigmoid]), first()?),
            "HardSigmoid" => {
                let (alpha, beta) = (finite("alpha", 0.2)?, finite("beta", 0.5)?);
                (
                    Op::Unary(vec![Unary::HardSigmoid { alpha, beta }]),
                    first()?,
                )
            }
            "HardSwish" => {
                let step = Unary::TimesHardSigmoid {
                    alpha: 1.0 / 6.0,
                    beta: 0.5,
                };
                (Op::Unary(vec![step]), first()?)
            }
            "LeakyRelu" => {
                let alpha = finite("alpha", 0.01)?;
                (Op::Unary(vec![Unary::LeakyRelu { alpha }]), first()?)
            }
            "Elu" => {
                let alpha = finite("alpha", 1.0)?;
                (Op::Unary(vec![Unary::Elu { alpha }]), first()?)
            }
            "Tanh" => (Op::Unary(vec![Unary::Tanh]), first()?),
            "Sqrt" => (Op::Unary(vec![Unary::Sqrt]), first()?),
            "Exp" => (Op::Unary(vec![Unary::Exp]), first()?),
            "Log" => (Op::Unary(vec![Unary::Log]), first()?),
            "Erf" => (Op::Unary(vec![Unary::Erf]), first()?),
            "Softplus" => (Op::Unary(vec![Unary::Softplus]), first()?),
            "Abs" => (Op::Unary(vec![Unary::Abs]), first()?),
            "Sign" => (Op::Unary(vec![Unary::Sign]), first()?),
            "Ceil" => (Op::Unary(vec![Unary::Ceil]), first()?),
            "Floor" => (Op::Unary(vec![Unary::Floor]), first()?),
            "Round" => (Op::Unary(vec![Unary::Round]), first()?),
            "Softsign" => (Op::Unary(vec![Unary::Softsign]), first()?),
            "Neg" => (Op::Unary(vec![times(-1.0)]), first()?),
            "Sin" | "Cos" | "Tan" | "Asin" | "Acos" | "Atan" | "Sinh" | "Cosh" | "Asinh"
            | "Acosh" | "Atanh" | "Expm1" | "Log1p" | "Mish" => {
                let function = match node.op_type {
                    "Sin" => Function::Sin,
                    "Cos" => Function::Cos,
                    "Tan" => Function::Tan,
                    "Asin" => Function::Asin,
                    "Acos" => Function::Acos,
                    "Atan" => Function::Atan,
                    "Sinh" => Function::Sinh,
                    "Cosh" => Function::Cosh,
                    "Asinh" => Function::Asinh,
                    "Acosh" => Function::Acosh,
                    "Atanh" => Function::Atanh,
                    "Expm1" => Function::Expm1,
                    "Log1p" => Function::Log1p,
                    _ => Function::Mish,
                };
                (Op::Unary(vec![Unary::Function(function)]), first()?)
            }
            "Gelu" => {
                let step = match attrs.text("approximate", "none")? {
                    "none" => Unary::Function(Function::Gelu),
                    "tanh" => Unary::GeluTanh,
                    other => return Err(invalid(node, format!("approximate {other:?}"))),
                };
                (Op::Unary(vec![step]), first()?)
            }
            "Selu" => {
                let alpha = finite("alpha", 1.673_263_2)?;
                let gamma = finite("gamma", 1.050_701)?;
                let steps = vec![Unary::Elu { alpha }, times(gamma)];
                (Op::Unary(steps), first()?)
            }
            "Celu" => {
                let alpha = finite("alpha", 1.0)?;
                // Of others the other side is 0, or the kernel's 1 / alpha is none: a GPU may take
                // a subnormal number for 0.
                if alpha <= 0.0 || !alpha.recip().is_normal() {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: Celu with an alpha of {alpha}",
                        node.name
                    )));
                }
                (Op::Unary(vec![Unary::Celu { alpha }]), first()?)
            }
            "Swish" => {
                let step = match finite("alpha", 1.0)? {
                    1.0 => Unary::TimesSigmoid,
                    // The kernel gives 0 where exp(-alpha * v) passes e^87. The number there is at
                    // most 1.4e-36 / |alpha|: up to 1.4e-6 at the smallest alpha that is taken, and
                    // more of a smaller one.
                    alpha if alpha.abs() < 1e-30 => {
                        return Err(Error::Unsupported(format!(
                            "ONNX node {:?}: Swish with an alpha of {alpha}",
                            node.name
                        )));
                    }
                    alpha => Unary::Swish { alpha },
                };
                (Op::Unary(vec![step]), first()?)
            }
            "ThresholdedRelu" => {
                let alpha = finite("alpha", 1.0)?;
                (Op::Unary(vec![Unary::Threshold { alpha }]), first()?)
            }
            "Shrink" => {
                let (bias, bound) = (finite("bias", 0.0)?, finite("lambd", 0.5)?);
                (Op::Unary(vec![Unary::Shrink { bias, bound }]), first()?)
            }
            "Reciprocal" => {
                let step = Unary::Scalar {
                    op: Arithmetic::Div,
                    value: 1.0,
                    reversed: true,
                };
                (Op::Unary(vec![step]), first()?)
            }
            "Relu" => {
                let relu = Activation {
                    min: Some(0.0),
                    max: None,
                };
                (Op::Unary(vec![Unary::Clamp(relu)]), first()?)
            }
            "Clip" => {
                // `unbounded` is the infinity that limits nothing. It becomes no bound, and what
                // else is not finite is refused: WGSL has no literal for it.
                let bound = |index: usize, attribute: &str, unbounded: f32| {
                    let given = match optional(index) {
                        Some(id) => {
                            if let Some(Data::F32(data)) = &values.values[id].data
                                && data.len() != 1
                            {
                                let count = data.len();
                                return Err(invalid(
                                    node,
                                    format!("{attribute} of {count} values, not one"),
                                ));
                            }
                            Some(values.floats(id, node, "a bound")?[0])
                        }
                        None => attrs.find(attribute, AttributeType::Float)?.map(|a| a.f),
                    };
                    match given {
                        Some(v) if v == unbounded => Ok(None),
                        Some(v) if !v.is_finite() => {
                            Err(invalid(node, format!("{attribute} is {v}")))
                        }
                        _ => Ok(given),
                    }
                };
                let clip = Activation {
                    min: bound(1, "min", f32::NEG_INFINITY)?,
                    max: bound(2, "max", f32::INFINITY)?,
                };
                (Op::Unary(vec![Unary::Clamp(clip)]), first()?)
            }
            "Concat" => {
                // Required since operator set 4: there is no default to take.
                let axis = attrs
                    .find("axis", AttributeType::Int)?
                    .ok_or_else(|| invalid(node, "no axis"))?
                    .i;
                (Op::Concat { axis }, all.clone())
            }
            "ArgMax" | "ArgMin" => (
                Op::Arg {
                    axis: attrs.int("axis", 0)?,
                    largest: node.op_type == "ArgMax",
                    last: attrs.int("select_last_index", 0)? != 0,
                    keep: attrs.int("keepdims", 1)? != 0,
                },
                first()?,
            ),
            "Softmax" | "LogSoftmax" => (
                Op::Softmax {
                    log: node.op_type == "LogSoftmax",
                    axis: attrs.int("axis", if opset >= 13 { -1 } else { 1 })?,
                    to_end: opset < 13,
                },
                first()?,
            ),
            "MatMul" => (Op::MatMul, all.clone()),
            "Einsum" => {
                // Required: an empty one says something else, that there is one scalar.
                attrs
                    .find("equation", AttributeType::String)?
                    .ok_or_else(|| invalid(node, "no equation"))?;
                let equation = attrs.text("equation", "")?.to_string();
                first()?;
                (Op::Einsum { equation }, all.clone())
            }
            reduce if Reduction::of(reduce).is_some() => (
                Op::Reduce {
                    reduction: Reduction::of(reduce).expect("just found"),
                    axes: attrs.ints("axes")?.map(<[i64]>::to_vec),
                    keep: attrs.int("keepdims", 1)? != 0,
                    noop: attrs.int("noop_with_empty_axes", 0)? != 0,
                },
                match axes_are_an_input(reduce, opset) {
                    true => all.clone(),
                    false => first()?,
                },
            ),
            "BatchNormalization" => {
                // Training computes the statistics from the batch; `spatial` 0 (opsets 7 and 8)
                // has one per element of a channel.
                for (name, inference) in [("training_mode", 0), ("spatial", 1)] {
                    let value = attrs.int(name, inference)?;
                    if value != inference {
                        return Err(Error::Unsupported(format!(
                            "ONNX node {:?}: BatchNormalization with {name} {value}",
                            node.name
                        )));
                    }
                }
                // Before opset 14 these outputs are all that tells training from inference.
                if node.outputs[1..].iter().any(|name| !name.is_empty()) {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: BatchNormalization with the outputs of training",
                        node.name
                    )));
                }
                let get = |index: usize, what: &str| {
                    values.floats(
                        *all.get(index)
                            .ok_or_else(|| invalid(node, format!("no {what}")))?,
                        node,
                        what,
                    )
                };
                let op = Op::BatchNormalization {
                    scale: get(1, "scale")?,
                    bias: get(2, "bias")?,
                    mean: get(3, "mean")?,
                    variance: get(4, "variance")?,
                    epsilon: attrs.float("epsilon", 1e-5)?,
                };
                (op, first()?)
            }
            "Reshape" => (
                Op::Reshape {
                    allowzero: attrs.int("allowzero", 0)? != 0,
                },
                all.clone(),
            ),
            "Flatten" => (
                Op::Flatten {
                    axis: attrs.int("axis", 1)?,
                },
                first()?,
            ),
            "Dropout" => {
                // Since opset 12 an input can turn the training behaviour on.
                if let Some(id) = optional(2)
                    && !matches!(&values.values[id].data, Some(Data::Bool(mode)) if mode[..] == [false])
                {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: Dropout whose training_mode is not a constant false",
                        node.name
                    )));
                }
                (Op::Identity, first()?)
            }
            "Identity" => (Op::Identity, first()?),
            "Shape" => (
                Op::Shape {
                    start: attrs.int("start", 0)?,
                    end: attrs.find("end", AttributeType::Int)?.map(|a| a.i),
                },
                first()?,
            ),
            "Gather" => (
                Op::Gather {
                    axis: attrs.int("axis", 0)?,
                },
                all.clone(),
            ),
            "Squeeze" | "Unsqueeze" => {
                let axes = attrs.ints("axes")?.map(<[i64]>::to_vec);
                // Without the attribute all inputs are kept: axes computed by shape arithmetic
                // are only known to the shape pass.
                let inputs = if axes.is_some() {
                    first()?
                } else {
                    all.clone()
                };
                let op = if node.op_type == "Squeeze" {
                    Op::Squeeze { axes }
                } else {
                    Op::Unsqueeze { axes }
                };
                (op, inputs)
            }
            "Transpose" => (
                Op::Transpose {
                    perm: attrs.ints("perm")?.map(<[i64]>::to_vec),
                },
                first()?,
            ),
            "Slice" if opset < 10 => {
                let needed = |name: &str| {
                    attrs
                        .ints(name)?
                        .map(<[i64]>::to_vec)
                        .ok_or_else(|| invalid(node, format!("no {name}")))
                };
                let given = SliceAttrs {
                    starts: needed("starts")?,
                    ends: needed("ends")?,
                    axes: attrs.ints("axes")?.map(<[i64]>::to_vec),
                };
                (Op::Slice { given: Some(given) }, first()?)
            }
            "Slice" => (Op::Slice { given: None }, all.clone()),
            "Expand" => (Op::Expand, all.clone()),
            "Pad" => {
                let fill = match attrs.text("mode", "constant")? {
                    // The shape pass checks it, when there is something to fill.
                    "constant" => Fill::Value(attrs.float("value", 0.0)?),
                    "edge" => Fill::Edge,
                    "reflect" => Fill::Reflect,
                    "wrap" if opset >= 19 => {
                        return Err(Error::Unsupported(format!(
                            "ONNX node {:?}: Pad with mode wrap",
                            node.name
                        )));
                    }
                    other => return Err(invalid(node, format!("unknown mode {other:?}"))),
                };
                let pads = attrs.ints("pads")?.map(<[i64]>::to_vec);
                (Op::Pad { fill, pads }, all.clone())
            }
            "Cast" => {
                let to = attrs
                    .find("to", AttributeType::Int)?
                    .ok_or_else(|| invalid(node, "no to"))?
                    .i;
                let to = i32::try_from(to).map_err(|_| invalid(node, format!("to is {to}")))?;
                (Op::Cast { to }, first()?)
            }
            "Range" => (Op::Range, all.clone()),
            "EyeLike" => {
                let to = match attrs.find("dtype", AttributeType::Int)?.map(|a| a.i) {
                    Some(to) => Some(
                        i32::try_from(to).map_err(|_| invalid(node, format!("dtype is {to}")))?,
                    ),
                    None => None,
                };
                let offset = attrs.int("k", 0)?;
                (Op::EyeLike { offset, to }, first()?)
            }
            "Resize" => {
                first()?;
                (resize(node, &attrs, opset)?, all.clone())
            }
            "ConstantOfShape" => {
                let value = match attrs.find("value", AttributeType::Tensor)? {
                    Some(attribute) => {
                        let tensor = attribute.t.as_ref();
                        let tensor = tensor.ok_or_else(|| invalid(node, "no value"))?;
                        let named = |what: String| format!("ONNX node {:?}: {what}", node.name);
                        let value = data_of(tensor, "value").map_err(|error| match error {
                            Error::Value(what) => Error::Value(named(what)),
                            Error::Unsupported(what) => Error::Unsupported(named(what)),
                            other => other,
                        })?;
                        if tensor.dims.iter().any(|d| *d != 1) {
                            return Err(invalid(
                                node,
                                format!("value of {:?}, not one element", tensor.dims),
                            ));
                        }
                        value
                    }
                    None => Data::F32(vec![0.0]),
                };
                (Op::ConstantOfShape { value }, all.clone())
            }
            "Split" => {
                let axis = attrs.int("axis", 0)?;
                let sizes = attrs.ints("split")?;
                let parts = outputs.len();
                if let Some(sizes) = sizes.filter(|sizes| sizes.len() != parts) {
                    return Err(invalid(
                        node,
                        format!("split has {} sizes for {parts} outputs", sizes.len()),
                    ));
                }
                let sizes: Option<Arc<[i64]>> = sizes.map(Arc::from);
                let offsets = Arc::new(OnceLock::new());
                if attrs.find("num_outputs", AttributeType::Int)?.is_some()
                    && node.inputs.get(1).is_some_and(|name| !name.is_empty())
                {
                    return Err(invalid(node, "both num_outputs and the sizes of the parts"));
                }
                let count = attrs.int("num_outputs", parts as i64)?;
                if usize::try_from(count).ok() != Some(parts) {
                    return Err(invalid(
                        node,
                        format!("num_outputs is {count} for {parts} outputs"),
                    ));
                }
                // One node per output.
                for (part, output) in outputs.iter().enumerate() {
                    if node.outputs[part].is_empty() {
                        continue;
                    }
                    nodes.push(Node {
                        name: format!("{} part {part}", short_name(&node.name)),
                        op: Op::Split {
                            axis,
                            part,
                            parts,
                            sizes: sizes.clone(),
                            uneven: opset >= 18,
                            offsets: offsets.clone(),
                        },
                        inputs: all.clone(),
                        outputs: vec![*output],
                        source,
                        kinds: Kinds::Any,
                    });
                }
                continue;
            }
            other => unreachable!("{other} passed the supported check"),
        };
        // The others (Dropout's mask, MaxPool's indices) are not computed: a node that reads one
        // is refused by the shape pass, as it has no shape.
        nodes.push(Node {
            name: short_name(&node.name),
            op,
            inputs,
            outputs: vec![outputs[0]],
            source,
            kinds: Kinds::Any,
        });
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};
    use std::sync::Arc;

    fn lowered(b: &ModelBuilder) -> crate::Result<Graph> {
        lower(&parse_model(&b.build())?)
    }

    fn refused_at(b: &ModelBuilder) -> Option<usize> {
        let at = Cell::new(None);
        let file = b.build();
        assert!(lower_at(&parse_model(&file).unwrap(), &at).is_err());
        at.get()
    }

    /// A model of a Relu from `x` to `a`, for a refused node to come after.
    fn after_a_relu() -> ModelBuilder {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2]).output("y", &[1, 2]);
        b.node("Relu", &["x"], &["a"], &[]);
        b
    }

    #[test]
    fn a_refusal_knows_its_node() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2]).output("y", &[1, 2]);
        b.floats("c", &[1], &[1.0]);
        b.node("Relu", &["x"], &["a"], &[]);
        b.node("Softplus", &["a", "a"], &["y"], &[]);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn a_refusal_counts_the_constant_nodes_before_it() {
        let mut b = after_a_relu();
        b.constant("c", &[1], 1, &1f32.to_le_bytes());
        b.node("Softplus", &["a", "a"], &["y"], &[]);
        assert_eq!(refused_at(&b), Some(2));
    }

    #[test]
    fn a_refused_non_max_suppression_is_the_node_named() {
        let mut b = after_a_relu();
        b.node("Frobnicate", &["a"], &["m"], &[]);
        b.node("NonMaxSuppression", &["m"], &["y"], &[]);
        assert_eq!(refused_at(&b), Some(2));
    }

    #[test]
    fn a_refused_constant_knows_its_node() {
        let mut b = after_a_relu();
        b.node("Constant", &[], &["y"], &[Attr::Str("value_string", "a")]);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn an_operator_we_do_not_have_knows_its_node() {
        let mut b = after_a_relu();
        b.node("Frobnicate", &["a"], &["m"], &[]);
        b.node("Frobnicate", &["m"], &["y"], &[]);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn a_node_that_writes_a_taken_name_is_known() {
        let mut b = after_a_relu();
        b.node("Relu", &["a"], &["x"], &[]);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn a_refusal_in_a_branch_is_about_its_if() {
        let mut branch = ModelBuilder::new(13);
        branch.output("out", &[1, 2]);
        branch.node("Softplus", &["a", "a"], &["out"], &[]);
        let branches = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut b = after_a_relu();
        b.bools("yes", &[], &[true]);
        b.node("If", &["yes"], &["y"], &branches);
        assert_eq!(refused_at(&b), Some(1));
    }

    #[test]
    fn conv_takes_its_weights_and_a_zero_bias() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 2, 3, 3], &[0.5; 18]);
        b.node(
            "Conv",
            &["x", "w"],
            &["y"],
            &[
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 0, 1, 0]),
            ],
        );
        let graph = lowered(&b).unwrap();
        let node = &graph.nodes[0];
        assert_eq!(node.inputs.len(), 1);
        assert_eq!(graph.values[node.inputs[0]].name, "x");
        let Op::Conv {
            kernel,
            strides,
            dilations,
            pads,
            group,
            out_channels,
            weights,
            bias,
            act,
            ..
        } = &node.op
        else {
            panic!()
        };
        assert_eq!(
            (*kernel, *strides, *dilations, *pads, *group, *out_channels),
            ([3, 3], [2, 2], [1, 1], [1, 0, 1, 0], 1, 1)
        );
        assert_eq!(
            (weights.len(), bias.as_slice(), act.is_empty()),
            (18, &[0.0f32][..], true)
        );
    }

    fn conv_with(attr: Attr) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 3, 3], &[0.5; 9]);
        b.node("Conv", &["x", "w"], &["y"], &[attr]);
        lowered(&b)
    }

    #[test]
    fn auto_pad_notset_means_use_pads_and_the_rest_is_unsupported() {
        assert!(conv_with(Attr::Str("auto_pad", "NOTSET")).is_ok());
        let Err(Error::Unsupported(message)) = conv_with(Attr::Str("auto_pad", "SAME_UPPER"))
        else {
            panic!()
        };
        assert!(
            message.contains("Conv_y") && message.contains("SAME_UPPER"),
            "{message}"
        );
    }

    #[test]
    fn a_negative_group_is_an_error_naming_the_node() {
        let Err(Error::Value(message)) = conv_with(Attr::Int("group", -1)) else {
            panic!()
        };
        assert!(message.contains("Conv_y"), "{message}");
    }

    fn conv(weight_dims: &[i64], bias: Option<&[f32]>, attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 2, 2, 2]);
        let count = weight_dims.iter().product::<i64>() as usize;
        b.floats("w", weight_dims, &vec![0.5; count]);
        let third = match bias {
            Some(data) => {
                b.floats("c", &[data.len() as i64], data);
                "c"
            }
            None => "",
        };
        b.node("Conv", &["x", "w", third], &["y"], attrs);
        lowered(&b)
    }

    fn transposed(
        weight_dims: &[i64],
        bias: Option<&[f32]>,
        attrs: &[Attr],
    ) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4, 4, 4]).output("y", &[1, 6, 4, 4]);
        let count = weight_dims.iter().product::<i64>() as usize;
        let data: Vec<f32> = (0..count).map(|i| i as f32).collect();
        b.floats("w", weight_dims, &data);
        let third = match bias {
            Some(data) => {
                b.floats("c", &[data.len() as i64], data);
                "c"
            }
            None => "",
        };
        b.node("ConvTranspose", &["x", "w", third], &["y"], attrs);
        lowered(&b)
    }

    #[test]
    fn transposed_weights_are_kept_by_output() {
        let graph = transposed(&[4, 3, 1, 1], None, &[Attr::Int("group", 2)]).unwrap();
        let Op::Conv {
            transposed: true,
            out_channels,
            weights,
            bias,
            output_padding,
            ..
        } = &graph.nodes[0].op
        else {
            panic!()
        };
        assert_eq!((*out_channels, *output_padding), (6, [0, 0]));
        assert_eq!(
            weights.as_slice(),
            [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]
        );
        assert_eq!(bias.as_slice(), [0.0; 6]);
    }

    #[test]
    fn what_a_transposed_conv_cannot_do_is_unsupported_by_name() {
        for (attr, what) in [
            (Attr::Ints("output_shape", &[8, 8]), "output_shape"),
            (Attr::Str("auto_pad", "SAME_UPPER"), "SAME_UPPER"),
        ] {
            let Err(Error::Unsupported(message)) = transposed(&[4, 6, 1, 1], None, &[attr]) else {
                panic!("{what}")
            };
            assert!(
                message.contains("ConvTranspose_y") && message.contains(what),
                "{message}"
            );
        }
    }

    #[test]
    fn output_padding_is_below_the_stride_or_the_dilation() {
        let of = |attrs: &[Attr]| transposed(&[4, 6, 3, 3], None, attrs);
        let strides = Attr::Ints("strides", &[3, 2]);
        let dilations = Attr::Ints("dilations", &[1, 4]);
        let graph = of(&[strides, dilations, Attr::Ints("output_padding", &[2, 3])]).unwrap();
        assert!(matches!(
            graph.nodes[0].op,
            Op::Conv {
                output_padding: [2, 3],
                ..
            }
        ));
        for bad in [&[3i64, 0][..], &[0, 4], &[-1, 0], &[1], &[0, 0, 0]] {
            let attrs = [
                Attr::Ints("strides", &[3, 2]),
                Attr::Ints("dilations", &[1, 4]),
                Attr::Ints("output_padding", bad),
            ];
            let Err(Error::Value(message)) = of(&attrs) else {
                panic!("{bad:?}")
            };
            assert!(
                message.contains("ConvTranspose_y") && message.contains("output_padding"),
                "{message}"
            );
        }
    }

    #[test]
    fn malformed_transposed_convs_are_errors() {
        let error = |result: crate::Result<Graph>, what: &str| {
            let Err(Error::Value(message)) = result else {
                panic!("{what}")
            };
            assert!(
                message.contains("ConvTranspose_y") && message.contains(what),
                "{message}"
            );
        };
        let dims = [4, 3, 1, 1];
        error(transposed(&[0, 6, 1, 1], None, &[]), "weights are");
        error(transposed(&[4, 6, 0, 1], None, &[]), "weights are");
        error(transposed(&[1 << 62, 0, 1, 1], None, &[]), "weights are");
        error(transposed(&dims, None, &[Attr::Int("group", 0)]), "group");
        error(transposed(&dims, None, &[Attr::Int("group", -2)]), "group");
        error(transposed(&dims, None, &[Attr::Int("group", 3)]), "group");
        error(
            transposed(&dims, None, &[Attr::Int("group", i64::MAX)]),
            "group",
        );
        error(transposed(&dims, Some(&[1.0; 4]), &[]), "bias");
        for attr in [
            Attr::Ints("kernel_shape", &[1]),
            Attr::Ints("strides", &[2]),
            Attr::Ints("dilations", &[1, 1, 1]),
            Attr::Ints("pads", &[0, 0]),
        ] {
            let Err(Error::Value(_)) = transposed(&dims, None, &[attr]) else {
                panic!()
            };
        }

        let node = |inputs: &[&str]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 1, 4, 4])
                .input("v", &[1, 1, 3, 3])
                .output("y", &[1, 1, 6, 6]);
            b.floats("w", &[1, 1, 3, 3], &[1.0; 9])
                .floats("c", &[1], &[0.0]);
            b.node("ConvTranspose", inputs, &["y"], &[]);
            lowered(&b)
        };
        error(node(&["x"]), "no weights");
        error(node(&["x", "w", "c", "c"]), "inputs");
        for inputs in [&["x", "v"][..], &["x", "w", "x"]] {
            let Err(Error::Unsupported(message)) = node(inputs) else {
                panic!("{inputs:?}")
            };
            assert!(message.contains("not a constant"), "{message}");
        }
    }

    fn gemm(weight_dims: &[i64], bias: Option<(&[i64], &[f32])>) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        let count = weight_dims.iter().product::<i64>() as usize;
        b.floats("w", weight_dims, &vec![1.0; count]);
        let third = match bias {
            Some((dims, data)) => {
                b.floats("c", dims, data);
                "c"
            }
            None => "",
        };
        b.node(
            "Gemm",
            &["x", "w", third],
            &["y"],
            &[Attr::Float("beta", 3.0)],
        );
        lowered(&b)
    }

    fn gemm_bias(graph: &Graph) -> &[f32] {
        let Op::Gemm { bias, .. } = &graph.nodes[0].op else {
            panic!()
        };
        bias
    }

    #[test]
    fn an_empty_bias_name_means_no_bias() {
        let graph = conv(&[2, 1, 3, 3], None, &[]).unwrap();
        let Op::Conv { bias, .. } = &graph.nodes[0].op else {
            panic!()
        };
        assert_eq!(bias, &[0.0, 0.0]);
        assert_eq!(gemm_bias(&gemm(&[3, 2], None).unwrap()), &[0.0, 0.0]);
    }

    #[test]
    fn a_single_gemm_bias_is_broadcast() {
        for dims in [&[][..], &[1], &[1, 1]] {
            let graph = gemm(&[3, 2], Some((dims, &[2.0]))).unwrap();
            assert_eq!(gemm_bias(&graph), &[6.0, 6.0]);
        }
    }

    #[test]
    fn a_gemm_bias_of_another_length_is_unsupported() {
        let Err(Error::Unsupported(message)) = gemm(&[3, 2], Some((&[3], &[1.0; 3]))) else {
            panic!()
        };
        assert!(message.contains("Gemm_y"), "{message}");
    }

    #[test]
    fn a_conv_bias_of_the_wrong_length_is_an_error() {
        let Err(Error::Value(message)) = conv(&[2, 1, 3, 3], Some(&[1.0]), &[]) else {
            panic!()
        };
        assert!(message.contains("Conv_y"), "{message}");
    }

    /// ONNX defines them; what is not supported is no malformed model.
    #[test]
    fn convolutions_and_pools_of_other_ranks_are_unsupported() {
        let unsupported = |result: crate::Result<Graph>, node: &str, only: &str| {
            let Err(Error::Unsupported(message)) = result else {
                panic!("{node}")
            };
            assert!(
                message.contains(node) && message.contains(only),
                "{message}"
            );
        };
        let dims = &[4, 1, 3, 3, 3];
        unsupported(conv(dims, None, &[]), "Conv_y", "only 1D and 2D");
        unsupported(
            transposed(dims, None, &[]),
            "ConvTranspose_y",
            "only 1D and 2D",
        );
        let pool = |op: &str, kernel: &[i64], dilations: &[i64]| {
            let mut b = ModelBuilder::new(19);
            b.input("x", &[1, 1, 8]).output("y", &[1, 1, 7]);
            let attrs = [
                Attr::Ints("kernel_shape", kernel),
                Attr::Ints("dilations", dilations),
            ];
            b.node(op, &["x"], &["y"], &attrs);
            lowered(&b)
        };
        for op in ["MaxPool", "AveragePool"] {
            let node = format!("{op}_y");
            // The rank first: without the dilations they would still be refused.
            unsupported(pool(op, &[2], &[2]), &node, "only 2D");
            unsupported(pool(op, &[2, 2, 2], &[1, 1, 1]), &node, "only 2D");
            assert!(matches!(pool(op, &[], &[]), Err(Error::Value(_))));
        }
        // Fewer than three dimensions are no weights of a convolution.
        assert!(matches!(conv(&[4, 1], None, &[]), Err(Error::Value(_))));
    }

    #[test]
    fn a_zero_weight_dimension_is_an_error() {
        for dims in [[1i64 << 62, 0, 3, 3], [0, 1, 3, 3], [1, 1, 0, 3]] {
            let Err(Error::Value(message)) = conv(&dims, None, &[]) else {
                panic!("{dims:?}")
            };
            assert!(message.contains("Conv_y"), "{message}");
        }
        for dims in [[0i64, 1 << 62], [1 << 62, 0]] {
            let Err(Error::Value(message)) = gemm(&dims, None) else {
                panic!("{dims:?}")
            };
            assert!(message.contains("Gemm_y"), "{message}");
        }
    }

    #[test]
    fn a_zero_stride_or_dilation_is_an_error() {
        for attr in [
            Attr::Ints("strides", &[0, 1]),
            Attr::Ints("dilations", &[1, 0]),
        ] {
            let Err(Error::Value(message)) = conv(&[2, 1, 3, 3], None, &[attr]) else {
                panic!()
            };
            assert!(message.contains("Conv_y"), "{message}");
        }
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 2, 2]);
        b.node(
            "MaxPool",
            &["x"],
            &["y"],
            &[Attr::Ints("kernel_shape", &[0, 2])],
        );
        assert!(matches!(lowered(&b), Err(Error::Value(_))));
    }

    fn clamp_of(graph: &Graph) -> Activation {
        let Op::Unary(steps) = &graph.nodes[0].op else {
            panic!()
        };
        let [Unary::Clamp(activation)] = steps[..] else {
            panic!("{steps:?}")
        };
        activation
    }

    #[test]
    fn clip_bounds_come_from_attributes_or_inputs() {
        let mut old = ModelBuilder::new(7);
        old.input("x", &[1, 4]).output("y", &[1, 4]);
        old.node(
            "Clip",
            &["x"],
            &["y"],
            &[Attr::Float("min", 0.0), Attr::Float("max", 6.0)],
        );
        let a = clamp_of(&lowered(&old).unwrap());
        assert_eq!((a.min, a.max), (Some(0.0), Some(6.0)));

        let mut new = ModelBuilder::new(12);
        new.input("x", &[1, 4]).output("y", &[1, 4]);
        new.floats("lo", &[], &[0.0]).floats("hi", &[1], &[6.0]);
        new.node("Clip", &["x", "lo", "hi"], &["y"], &[]);
        let graph = lowered(&new).unwrap();
        let a = clamp_of(&graph);
        assert_eq!(
            (a.min, a.max, graph.nodes[0].inputs.len()),
            (Some(0.0), Some(6.0), 1)
        );
    }

    /// A Clip with these bounds, given as attributes (opset 7) or as inputs.
    fn clip(min: f32, max: f32, inputs: bool) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(if inputs { 12 } else { 7 });
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        if inputs {
            b.floats("lo", &[], &[min]).floats("hi", &[], &[max]);
            b.node("Clip", &["x", "lo", "hi"], &["y"], &[]);
        } else {
            let attrs = [Attr::Float("min", min), Attr::Float("max", max)];
            b.node("Clip", &["x"], &["y"], &attrs);
        }
        lowered(&b)
    }

    #[test]
    fn an_infinite_clip_bound_is_no_bound() {
        for inputs in [false, true] {
            let graph = clip(f32::NEG_INFINITY, f32::INFINITY, inputs).unwrap();
            let a = clamp_of(&graph);
            assert_eq!((a.min, a.max), (None, None));
        }
    }

    #[test]
    fn a_clip_bound_that_nothing_satisfies_is_an_error() {
        for (min, max) in [
            (f32::NAN, 6.0),
            (0.0, f32::NAN),
            (f32::INFINITY, 6.0),
            (0.0, f32::NEG_INFINITY),
        ] {
            for inputs in [false, true] {
                let Err(Error::Value(message)) = clip(min, max, inputs) else {
                    panic!("{min}..{max} was accepted")
                };
                assert!(message.contains("Clip_y"), "{message}");
            }
        }
    }

    #[test]
    fn gemm_weights_are_rows_by_columns() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        b.floats("w", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .floats("c", &[2], &[10.0, 20.0]);
        b.node(
            "Gemm",
            &["x", "w", "c"],
            &["y"],
            &[Attr::Float("alpha", 2.0)],
        );
        let Op::Gemm {
            rows,
            columns,
            weights,
            bias,
        } = &lowered(&b).unwrap().nodes[0].op
        else {
            panic!()
        };
        // transB is 0: w is [columns][rows], transposed here, times alpha.
        assert_eq!((*rows, *columns), (2, 3));
        assert_eq!(weights, &[2.0, 6.0, 10.0, 4.0, 8.0, 12.0]);
        assert_eq!(bias, &[10.0, 20.0]);
    }

    #[test]
    fn every_unsupported_operator_is_listed() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("IsNaN", &["x"], &["a"], &[])
            .node("IsNaN", &["a"], &["b"], &[])
            .node("Det", &["b"], &["y"], &[]);
        let Err(Error::Unsupported(message)) = lowered(&b) else {
            panic!()
        };
        assert!(
            message.contains("IsNaN (opset 12; nodes IsNaN_a, IsNaN_b)")
                && message.contains("Det (opset 12; nodes Det_y)"),
            "{message}"
        );
    }

    /// Of a very large one the reciprocal is 0 for many GPUs, and with it the result.
    #[test]
    fn a_celu_of_an_alpha_out_of_range_is_refused() {
        for alpha in [3e38, 0.0, -1.0, 1e-39] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node("Celu", &["x"], &["y"], &[Attr::Float("alpha", alpha)]);
            let refused = lowered(&b);
            assert!(matches!(refused, Err(Error::Unsupported(_))), "{alpha}");
        }
    }

    /// Where the kernel makes 0 of a small exp, x times it must be too small to matter.
    #[test]
    fn a_swish_of_an_alpha_near_0_is_refused() {
        for alpha in [0.0, 1e-36, -1e-36] {
            let mut b = ModelBuilder::new(22);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node("Swish", &["x"], &["y"], &[Attr::Float("alpha", alpha)]);
            let refused = lowered(&b);
            assert!(matches!(refused, Err(Error::Unsupported(_))), "{alpha}");
        }
    }

    #[test]
    fn suppression_says_to_export_without_it() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("NonMaxSuppression", &["x"], &["y"], &[]);
        let Err(Error::Unsupported(message)) = lowered(&b) else {
            panic!()
        };
        assert!(message.contains("export the model without"), "{message}");
    }

    #[test]
    fn the_operators_of_a_model_include_those_of_its_branches() {
        use crate::onnx::Model;
        let mut then_branch = ModelBuilder::new(13);
        then_branch.output("out", &[1]);
        then_branch.constant("c", &[1], 1, &[0; 4]);
        then_branch.node("Add", &["x", "c"], &["out"], &[]);
        let mut else_branch = ModelBuilder::new(13);
        else_branch.output("out", &[1]);
        else_branch.node("Erf", &["x"], &["out"], &[]);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        b.bools("yes", &[], &[true]);
        let branches = [
            Attr::Graph("then_branch", &then_branch),
            Attr::Graph("else_branch", &else_branch),
        ];
        b.node("If", &["yes"], &["v"], &branches);
        b.node("Add", &["v", "x"], &["y"], &[]);
        let model = Model::load(&b.build()).unwrap();
        let operators: Vec<(&str, usize)> = model
            .operators()
            .iter()
            .map(|o| (o.name.as_str(), o.count))
            .collect();
        assert_eq!(
            operators,
            [("Add", 2), ("Constant", 1), ("Erf", 1), ("If", 1)]
        );
    }

    #[test]
    fn model_summary() {
        use crate::onnx::{Dim, ElementType, Model};
        let mut b = ModelBuilder::new(12);
        b.input("x", &[-1, 4])
            .input_of("half", 10, None)
            .input_of("odd", 99, Some(&[]))
            .output_of("y", 7, Some(&[-1, 4]));
        b.floats("w", &[4], &[0.0; 4]);
        b.domain_version("com.microsoft", 3);
        b.node("Relu", &["x"], &["a"], &[])
            .node("Erf", &["a"], &["b"], &[])
            .node("Erf", &["b"], &["c"], &[])
            .node_in("com.microsoft", "Erf", &["c"], &["d"], &[])
            .node_in("nowhere", "Erf", &["d"], &["y"], &[]);
        let model = Model::load(&b.build()).unwrap();
        let of = |values: &[crate::onnx::ValueInfo]| {
            values
                .iter()
                .map(|v| (v.name.clone(), v.element_type, v.shape.clone()))
                .collect::<Vec<_>>()
        };
        let free = Some(vec![Dim::Free("N".into()), Dim::Fixed(4)]);
        assert_eq!(
            of(model.inputs()),
            [
                ("x".to_string(), ElementType::Float32, free.clone()),
                ("half".to_string(), ElementType::Float16, None),
                ("odd".to_string(), ElementType::Other(99), Some(vec![])),
            ]
        );
        assert_eq!(
            of(model.outputs()),
            [("y".to_string(), ElementType::Int64, free)]
        );
        let operators: Vec<(&str, i64, usize)> = model
            .operators()
            .iter()
            .map(|o| (o.name.as_str(), o.opset, o.count))
            .collect();
        assert_eq!(
            operators,
            [
                ("Erf", 12, 2),
                ("Relu", 12, 1),
                ("com.microsoft.Erf", 3, 1),
                ("nowhere.Erf", 0, 1),
            ]
        );
    }

    fn normalized(attr: Attr) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(14);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("one", &[1], &[1.0]);
        b.node(
            "BatchNormalization",
            &["x", "one", "one", "one", "one"],
            &["y"],
            &[attr],
        );
        lowered(&b)
    }

    #[test]
    fn batch_normalization_in_training_or_not_spatial_is_unsupported() {
        for (name, value) in [("training_mode", 1), ("spatial", 0)] {
            let Err(Error::Unsupported(message)) = normalized(Attr::Int(name, value)) else {
                panic!("{name} = {value} was accepted")
            };
            assert!(
                message.contains("BatchNormalization_y") && message.contains(name),
                "{message}"
            );
        }
        for attr in [
            Attr::Int("training_mode", 0),
            Attr::Int("spatial", 1),
            Attr::Float("momentum", 0.5),
        ] {
            assert!(normalized(attr).is_ok());
        }
    }

    /// `mode` is the name of the third input; `training` the constant called "t".
    fn dropout(mode: &str, training: bool) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.floats("ratio", &[], &[0.5]).bools("t", &[], &[training]);
        b.node("Dropout", &["x", "ratio", mode], &["y"], &[]);
        lowered(&b)
    }

    #[test]
    fn dropout_is_the_identity_only_outside_training() {
        for mode in ["t", ""] {
            let graph = dropout(mode, false).unwrap();
            assert!(matches!(graph.nodes[0].op, Op::Identity));
            assert_eq!(graph.nodes[0].inputs.len(), 1);
        }
        // "later" is no constant: what it will hold is not known.
        for mode in ["t", "later"] {
            let Err(Error::Unsupported(message)) = dropout(mode, true) else {
                panic!("training_mode {mode:?} was accepted")
            };
            assert!(message.contains("Dropout_y"), "{message}");
        }
    }

    fn unsupported_error(result: crate::Result<Graph>, parts: &[&str]) {
        match result {
            Err(Error::Unsupported(message)) => {
                assert!(parts.iter().all(|p| message.contains(p)), "{message}")
            }
            Err(other) => panic!("{other}, expected {parts:?} to be unsupported"),
            Ok(_) => panic!("accepted, expected {parts:?} to be unsupported"),
        }
    }

    #[test]
    fn a_constant_of_another_type_is_unsupported_by_name() {
        for (data_type, size, name) in [
            (10, 2, "float16"),
            (11, 8, "double"),
            (3, 1, "int8"),
            (2, 1, "uint8"),
            (16, 2, "bfloat16"),
            (77, 1, "type 77"),
        ] {
            let build = |node: bool| {
                let mut b = ModelBuilder::new(13);
                b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
                let data = vec![0; size];
                if node {
                    b.constant("w", &[1, 1, 1, 1], data_type, &data);
                } else {
                    b.raw("w", &[1, 1, 1, 1], data_type, &data);
                }
                b.node("Conv", &["x", "w"], &["y"], &[]);
                lowered(&b)
            };
            unsupported_error(build(false), &["\"w\"", name]);
            unsupported_error(build(true), &["\"w\"", name]);
        }
    }

    #[test]
    fn a_constant_nothing_reads_may_be_of_any_type() {
        let mut b = ModelBuilder::new(13);
        // Listed among the inputs too, as old files do: it must not become an input.
        b.input("x", &[1, 4])
            .input_of("left", 10, Some(&[1]))
            .output("y", &[1, 4]);
        b.raw("left", &[1], 10, &[0, 0]);
        b.constant("over", &[1], 11, &[0; 8]);
        b.node("Relu", &["x"], &["y"], &[]);
        assert_eq!(lowered(&b).unwrap().inputs.len(), 1);
        // Read as a graph output, it counts as used.
        b.output_of("left", 1, None);
        unsupported_error(lowered(&b), &["\"left\"", "float16"]);
    }

    #[test]
    fn a_constant_may_be_given_as_numbers() {
        let with = |opset: i64, attr: Attr| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[2]).output("y", &[2]);
            b.node("Constant", &[], &["c"], &[attr]);
            b.node("Pow", &["x", "c"], &["y"], &[]);
            lowered(&b)
        };
        let floats = [0.5, 2.0];
        for (attr, shape, data) in [
            (
                Attr::Float("value_float", 0.5),
                vec![],
                Data::F32(vec![0.5]),
            ),
            (
                Attr::Floats("value_floats", &floats),
                vec![2],
                Data::F32(floats.to_vec()),
            ),
            (Attr::Int("value_int", -3), vec![], Data::I64(vec![-3])),
            (
                Attr::Ints("value_ints", &[2, 3]),
                vec![2],
                Data::I64(vec![2, 3]),
            ),
        ] {
            let graph = with(12, attr).unwrap();
            let value = &graph.values[graph.nodes[0].inputs[1]];
            assert_eq!((&value.shape, &value.data), (&Some(shape), &Some(data)));
        }
        let refused = |result: crate::Result<Graph>| match result {
            Err(Error::Value(message)) => assert!(message.contains("Constant_c"), "{message}"),
            _ => panic!("expected a malformed Constant"),
        };
        refused(with(11, Attr::Float("value_float", 0.5)));
        // The file says it is an int (2).
        refused(with(12, Attr::Typed(2, &Attr::Float("value_float", 0.5))));
        unsupported_error(
            with(12, Attr::Str("value_string", "a")),
            &["Constant_c", "value_string"],
        );
    }

    #[test]
    fn integers_of_both_sizes_are_constants() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[2, 2]);
        b.raw("t", &[2], 6, &[2, 0, 0, 0, 2, 0, 0, 0]);
        b.node("Reshape", &["x", "t"], &["y"], &[]);
        let graph = lowered(&b).unwrap();
        let target = graph.nodes[0].inputs[1];
        assert_eq!(graph.values[target].data, Some(Data::I64(vec![2, 2])));
    }

    #[test]
    fn inputs_and_outputs_of_other_types_are_unsupported() {
        let relu = |input: i64, output: i64| {
            let mut b = ModelBuilder::new(13);
            b.input_of("x", input, Some(&[1, 4]))
                .output_of("y", output, Some(&[1, 4]));
            b.node("Relu", &["x"], &["y"], &[]);
            lowered(&b)
        };
        assert!(relu(1, 1).is_ok());
        // The shape pass refuses the operators that take no integers.
        assert!(relu(7, 6).is_ok());
        unsupported_error(relu(12, 1), &["input \"x\"", "uint32"]);
        unsupported_error(relu(10, 10), &["input \"x\"", "float16"]);
        unsupported_error(relu(1, 11), &["output \"y\"", "double"]);
        unsupported_error(relu(1, 9), &["output \"y\"", "bool"]);
    }

    fn value_error(result: crate::Result<Graph>, parts: &[&str]) {
        match result {
            Err(Error::Value(message)) => {
                assert!(parts.iter().all(|p| message.contains(p)), "{message}")
            }
            Err(other) => panic!("{other}, expected an error about {parts:?}"),
            Ok(_) => panic!("accepted, expected an error about {parts:?}"),
        }
    }

    /// Conv(x, w) -> y, then what `more` adds.
    fn after_a_conv(more: impl Fn(&mut ModelBuilder)) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.node("Conv", &["x", "w"], &["y"], &[]);
        more(&mut b);
        lowered(&b)
    }

    #[test]
    fn a_node_cannot_write_a_graph_input() {
        let result = after_a_conv(|b| {
            b.node("Flatten", &["x"], &["x"], &[]);
        });
        value_error(result, &["Flatten_x", "\"x\""]);
    }

    #[test]
    fn a_node_cannot_write_an_initializer() {
        let result = after_a_conv(|b| {
            b.node("Relu", &["y"], &["w"], &[]);
        });
        value_error(result, &["Relu_w", "\"w\""]);
        // Even one that is skipped for its type.
        let result = after_a_conv(|b| {
            b.raw("half", &[1], 10, &[0, 0]);
            b.node("Relu", &["y"], &["half"], &[]);
        });
        value_error(result, &["Relu_half", "\"half\""]);
    }

    #[test]
    fn two_nodes_cannot_write_one_value() {
        let result = after_a_conv(|b| {
            b.node("Relu", &["x"], &["y"], &[]);
        });
        value_error(result, &["Relu_y", "\"y\""]);
        // Nor one node twice, nor through an output that is dropped.
        let result = after_a_conv(|b| {
            b.node("Dropout", &["y"], &["a", "a"], &[]);
        });
        value_error(result, &["Dropout_a", "\"a\""]);
        let result = after_a_conv(|b| {
            b.node("Dropout", &["y"], &["a", "y"], &[]);
        });
        value_error(result, &["Dropout_a", "\"y\""]);
        // Omitted outputs have no name to repeat.
        assert!(
            after_a_conv(|b| {
                b.node("Dropout", &["y"], &["a", ""], &[]);
                b.node("Dropout", &["y"], &["b", ""], &[]);
            })
            .is_ok()
        );
    }

    #[test]
    fn a_constant_node_writes_a_value_of_its_own() {
        for taken in ["x", "w", "y"] {
            let result = after_a_conv(|b| {
                b.constant(taken, &[1], 1, &[0; 4]);
            });
            value_error(result, &[&format!("Constant_{taken}")]);
        }
        let result = after_a_conv(|b| {
            b.constant("c", &[1], 1, &[0; 4])
                .constant("c", &[1], 1, &[0; 4]);
        });
        value_error(result, &["Constant_c"]);
    }

    #[test]
    fn two_initializers_or_inputs_of_one_name_are_an_error() {
        let result = after_a_conv(|b| {
            b.floats("w", &[1, 1, 1, 1], &[2.0]);
        });
        value_error(result, &["\"w\""]);
        let result = after_a_conv(|b| {
            b.input("x", &[1, 1, 4, 4]);
        });
        value_error(result, &["\"x\""]);
    }

    #[test]
    fn an_initializer_may_be_listed_among_the_inputs() {
        let graph = after_a_conv(|b| {
            b.input("w", &[1, 1, 1, 1]);
        })
        .unwrap();
        assert_eq!(graph.inputs.len(), 1);
        assert_eq!(graph.values[graph.inputs[0]].name, "x");
    }

    #[test]
    fn an_operator_set_out_of_range_is_unsupported() {
        let relu = |opset: i64| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node("Relu", &["x"], &["y"], &[]);
            lowered(&b)
        };
        assert!(relu(7).is_ok() && relu(29).is_ok());
        unsupported_error(relu(6), &["6", "7"]);
        unsupported_error(relu(30), &["30", "29"]);
        unsupported_error(relu(99), &["99", "29"]);
    }

    #[test]
    fn an_omitted_first_output_is_an_error() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("indices", &[1, 1, 2, 2]);
        b.node(
            "MaxPool",
            &["x"],
            &["", "indices"],
            &[Attr::Ints("kernel_shape", &[2, 2])],
        );
        value_error(lowered(&b), &["MaxPool_", "first output"]);
        let result = after_a_conv(|b| {
            b.constant("", &[1], 1, &[0; 4]);
        });
        value_error(result, &["Constant_", "first output"]);
    }

    #[test]
    fn a_kernel_shape_must_be_that_of_the_weights() {
        let with = |shape: &[i64]| conv(&[2, 1, 3, 2], None, &[Attr::Ints("kernel_shape", shape)]);
        assert!(with(&[3, 2]).is_ok());
        for shape in [&[2i64, 3][..], &[3], &[3, 2, 1], &[], &[-3, 2]] {
            value_error(with(shape), &["Conv_y", "kernel_shape"]);
        }
    }

    #[test]
    fn an_attribute_of_another_type_is_an_error_when_the_file_says_so() {
        // FLOAT 1, INT 2, STRING 3, TENSOR 4, INTS 7
        for (right, wrong, attr) in [
            (7, 2, Attr::Ints("strides", &[1, 1])),
            (7, 6, Attr::Ints("pads", &[0, 0, 0, 0])),
            (2, 1, Attr::Int("group", 1)),
            (3, 2, Attr::Str("auto_pad", "NOTSET")),
        ] {
            assert!(conv_with(Attr::Typed(right, &attr)).is_ok());
            // UNDEFINED says no more than a type left out.
            assert!(conv_with(Attr::Typed(0, &attr)).is_ok());
            let (Attr::Ints(name, _) | Attr::Int(name, _) | Attr::Str(name, _)) = attr else {
                panic!()
            };
            value_error(conv_with(Attr::Typed(wrong, &attr)), &["Conv_y", name]);
        }
        // Stored as an integer, it would be read as the 0.0 of a missing float.
        for name in ["min", "max"] {
            let mut b = ModelBuilder::new(7);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node(
                "Clip",
                &["x"],
                &["y"],
                &[Attr::Typed(2, &Attr::Int(name, 6))],
            );
            value_error(lowered(&b), &["Clip_y", name]);
        }
        let mut b = ModelBuilder::new(15);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node(
            "Shape",
            &["x"],
            &["s"],
            &[Attr::Typed(1, &Attr::Float("end", 1.0))],
        );
        value_error(lowered(&b), &["Shape_s", "end"]);
        let mut b = ModelBuilder::new(15);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node(
            "Constant",
            &[],
            &["c"],
            &[Attr::Typed(2, &Attr::Int("value", 1))],
        );
        value_error(lowered(&b), &["Constant_c", "value"]);
    }

    #[test]
    fn an_einsum_needs_its_equation() {
        let of = |attrs: &[Attr]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[]).output("y", &[]);
            b.node("Einsum", &["x"], &["y"], attrs);
            lowered(&b)
        };
        value_error(of(&[]), &["Einsum_y", "no equation"]);
        // There, and empty: one scalar.
        assert!(of(&[Attr::Str("equation", "")]).is_ok());
    }

    #[test]
    fn a_concat_needs_its_axis() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4]).output("y", &[2, 4]);
        b.node("Concat", &["x", "x"], &["y"], &[]);
        value_error(lowered(&b), &["Concat_y", "no axis"]);
    }

    #[test]
    fn a_constant_whose_value_holds_no_tensor_is_malformed() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        // The attribute says it is a tensor and has none.
        let empty = Attr::Typed(4, &Attr::Int("value", 1));
        b.node("Constant", &[], &["c"], &[empty])
            .node("Relu", &["x"], &["y"], &[]);
        value_error(lowered(&b), &["Constant_c", "no tensor"]);
    }

    #[test]
    fn a_constant_of_text_is_unsupported() {
        let constant = |attrs: &[Attr]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node("Constant", &[], &["c"], attrs)
                .node("Relu", &["x"], &["y"], &[]);
            lowered(&b)
        };
        unsupported_error(
            constant(&[Attr::Str("value_string", "a")]),
            &["Constant_c", "value_string"],
        );
        value_error(constant(&[]), &["Constant_c"]);
    }

    #[test]
    fn batch_normalization_with_the_outputs_of_training_is_unsupported() {
        let normalized = |outputs: &[&str]| {
            let mut b = ModelBuilder::new(9);
            b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
            b.floats("one", &[1], &[1.0]);
            let inputs = ["x", "one", "one", "one", "one"];
            b.node("BatchNormalization", &inputs, outputs, &[]);
            lowered(&b)
        };
        assert!(normalized(&["y"]).is_ok() && normalized(&["y", "", ""]).is_ok());
        unsupported_error(
            normalized(&["y", "mean", "var"]),
            &["BatchNormalization_y", "training"],
        );
    }

    #[test]
    fn a_zero_beta_drops_the_gemm_bias() {
        let mut b = ModelBuilder::new(29);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        b.floats("w", &[3, 2], &[1.0; 6])
            .floats("c", &[2], &[f32::INFINITY, f32::NAN]);
        b.node(
            "Gemm",
            &["x", "w", "c"],
            &["y"],
            &[Attr::Float("beta", 0.0)],
        );
        assert_eq!(gemm_bias(&lowered(&b).unwrap()), &[0.0, 0.0]);
    }

    fn unary(op: &str, attrs: &[Attr]) -> crate::Result<Vec<Unary>> {
        let mut b = ModelBuilder::new(14);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node(op, &["x"], &["y"], attrs);
        let Op::Unary(steps) = lowered(&b)?.nodes.remove(0).op else {
            panic!("{op}")
        };
        Ok(steps)
    }

    #[test]
    fn activations_take_the_defaults_of_the_operators() {
        for (op, step) in [
            ("Sigmoid", Unary::Sigmoid),
            (
                "HardSigmoid",
                Unary::HardSigmoid {
                    alpha: 0.2,
                    beta: 0.5,
                },
            ),
            (
                "HardSwish",
                Unary::TimesHardSigmoid {
                    alpha: 1.0 / 6.0,
                    beta: 0.5,
                },
            ),
            ("LeakyRelu", Unary::LeakyRelu { alpha: 0.01 }),
            ("Elu", Unary::Elu { alpha: 1.0 }),
            ("Tanh", Unary::Tanh),
            ("Sqrt", Unary::Sqrt),
            ("Exp", Unary::Exp),
        ] {
            assert_eq!(unary(op, &[]).unwrap(), [step], "{op}");
        }
    }

    #[test]
    fn an_activation_attribute_wgsl_cannot_write_is_an_error() {
        for (op, name) in [
            ("HardSigmoid", "alpha"),
            ("HardSigmoid", "beta"),
            ("LeakyRelu", "alpha"),
            ("Elu", "alpha"),
        ] {
            for value in [f32::NAN, f32::INFINITY] {
                let Err(Error::Value(message)) = unary(op, &[Attr::Float(name, value)]) else {
                    panic!("{op} {name} = {value} was accepted")
                };
                assert!(
                    message.contains(&format!("{op}_y")) && message.contains(name),
                    "{message}"
                );
            }
        }
    }

    /// `op` on `count` inputs that are all x.
    fn with_inputs(opset: i64, op: &str, count: usize, attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[1]).output("y", &[1]);
        b.node(op, &vec!["x"; count], &["y"], attrs);
        lowered(&b)
    }

    #[test]
    fn too_many_inputs_are_an_error() {
        let to = [Attr::Int("to", 1)];
        for (opset, op, most) in [
            (9, "Slice", 1),
            (13, "Slice", 5),
            (13, "Expand", 2),
            (10, "Pad", 1),
            (17, "Pad", 3),
            (18, "Pad", 4),
            (12, "Split", 1),
            (13, "Split", 2),
            (12, "Squeeze", 1),
            (13, "Squeeze", 2),
            (12, "Unsqueeze", 1),
            (13, "Unsqueeze", 2),
            (13, "MatMul", 2),
            (13, "Softmax", 1),
            (17, "ReduceMean", 1),
            (18, "ReduceMean", 2),
            (17, "ReduceMax", 1),
            (18, "ReduceMax", 2),
            (17, "ReduceL2", 1),
            (18, "ReduceL2", 2),
            (13, "Transpose", 1),
            (13, "Range", 3),
            (16, "Where", 3),
            (13, "Equal", 2),
            (13, "EyeLike", 1),
            (13, "Gather", 2),
            (13, "Cast", 1),
            (13, "ConstantOfShape", 1),
        ] {
            let attrs: &[Attr] = match op {
                "Cast" => &to,
                "Slice" if opset < 10 => &[Attr::Ints("starts", &[0]), Attr::Ints("ends", &[1])],
                "Squeeze" | "Unsqueeze" if opset < 13 => &[Attr::Ints("axes", &[0])],
                _ => &[],
            };
            assert!(with_inputs(opset, op, most, attrs).is_ok(), "{op} {opset}");
            value_error(
                with_inputs(opset, op, most + 1, attrs),
                &[&format!("{op}_y"), "inputs"],
            );
        }
    }

    #[test]
    fn a_maximum_or_sum_of_many_is_joined_two_by_two() {
        for op in ["Max", "Min", "Sum", "Mean"] {
            let one = with_inputs(13, op, 1, &[]).unwrap();
            assert!(matches!(one.nodes[0].op, Op::Identity));
            let two = with_inputs(13, op, 2, &[]).unwrap();
            assert!(matches!(two.nodes[0].op, Op::Binary { .. }));
            let four = with_inputs(13, op, 4, &[]).unwrap();
            let joins = (four.nodes.iter()).filter(|n| matches!(n.op, Op::Binary { .. }));
            assert_eq!(joins.count(), 3);
            assert_eq!(four.nodes.len(), 3 + usize::from(op == "Mean"));
            value_error(with_inputs(13, op, 0, &[]), &["no input"]);
        }
    }

    #[test]
    fn a_sum_of_more_inputs_than_a_model_has_dispatches_is_refused() {
        for op in ["Max", "Min", "Sum", "Mean"] {
            let node = format!("{op}_y");
            unsupported_error(with_inputs(13, op, 4097, &[]), &[&node, "4097 inputs"]);
        }
    }

    #[test]
    fn a_conv_takes_three_inputs_and_no_output_padding() {
        let of = |inputs: &[&str], attrs: &[Attr]| {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 2, 2]);
            b.floats("w", &[1, 1, 3, 3], &[1.0; 9])
                .floats("c", &[1], &[0.0]);
            b.node("Conv", inputs, &["y"], attrs);
            lowered(&b)
        };
        assert!(of(&["x", "w", "c"], &[]).is_ok());
        value_error(of(&["x", "w", "c", "c"], &[]), &["Conv_y", "inputs"]);
        for padding in [[0i64, 0], [1, 1]] {
            value_error(
                of(&["x", "w"], &[Attr::Ints("output_padding", &padding)]),
                &["Conv_y", "Conv has no attribute output_padding"],
            );
        }
    }

    #[test]
    fn an_attribute_the_opset_does_not_have_is_an_error() {
        let list = [1i64];
        for (opset, op, name) in [
            (13, "Split", "split"),
            (17, "Split", "num_outputs"),
            (13, "Squeeze", "axes"),
            (13, "Unsqueeze", "axes"),
            (18, "ReduceMean", "axes"),
            (17, "ReduceMean", "noop_with_empty_axes"),
            (18, "ReduceMax", "axes"),
            (17, "ReduceL2", "noop_with_empty_axes"),
            (11, "Pad", "pads"),
            (10, "Slice", "starts"),
            (10, "Slice", "ends"),
            (10, "Slice", "axes"),
            (14, "Shape", "start"),
            (14, "Shape", "end"),
            (13, "Reshape", "allowzero"),
            (18, "Cast", "saturate"),
            (23, "Cast", "round_mode"),
        ] {
            let attr = match name {
                "num_outputs" | "start" | "end" | "allowzero" | "saturate" => Attr::Int(name, 1),
                "round_mode" => Attr::Str(name, "up"),
                _ => Attr::Ints(name, &list),
            };
            value_error(
                with_inputs(opset, op, 1, &[attr]),
                &[&format!("{op}_y"), name, "operator set"],
            );
        }
        // Sizes and a number of parts would be two answers to one question.
        value_error(
            with_inputs(18, "Split", 2, &[Attr::Int("num_outputs", 1)]),
            &["Split_y", "num_outputs"],
        );
    }

    #[test]
    fn a_split_list_has_one_size_for_each_output() {
        value_error(
            with_inputs(11, "Split", 1, &[Attr::Ints("split", &[1, 1])]),
            &["Split_y", "split"],
        );
    }

    #[test]
    fn the_parts_of_a_split_share_one_list_of_sizes() {
        let mut b = ModelBuilder::new(11);
        b.input("x", &[3]).output("a", &[1]);
        b.node(
            "Split",
            &["x"],
            &["a", "b", "c"],
            &[Attr::Ints("split", &[1, 1, 1])],
        );
        let graph = lowered(&b).unwrap();
        let lists: Vec<_> = graph
            .nodes
            .iter()
            .map(|node| match &node.op {
                Op::Split {
                    sizes: Some(sizes), ..
                } => sizes,
                _ => panic!("no sizes"),
            })
            .collect();
        assert_eq!(lists.len(), 3);
        assert!(lists.iter().all(|list| Arc::ptr_eq(list, lists[0])));
    }

    #[test]
    fn a_value_constants_cannot_hold_names_its_node() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        // 11 is double.
        let value = 1f64.to_le_bytes();
        b.node(
            "ConstantOfShape",
            &["x"],
            &["y"],
            &[Attr::Tensor("value", &[1], 11, &value)],
        );
        unsupported_error(lowered(&b), &["ConstantOfShape_y", "double"]);
    }

    #[test]
    fn softmax_before_opset_13_joins_the_dimensions_after_its_axis() {
        for (opset, axis, to_end) in [(11, 1, true), (12, 1, true), (13, -1, false)] {
            let graph = with_inputs(opset, "Softmax", 1, &[]).unwrap();
            let Op::Softmax {
                axis: a, to_end: t, ..
            } = graph.nodes[0].op
            else {
                panic!()
            };
            assert_eq!((a, t), (axis, to_end), "opset {opset}");
        }
    }

    #[test]
    fn a_gemm_bias_is_taken_by_its_shape() {
        for (dims, data) in [
            (&[1, 4][..], &[1.0, 2.0, 3.0, 4.0][..]),
            (&[4], &[1.0, 2.0, 3.0, 4.0]),
            (&[1], &[2.0]),
            (&[], &[2.0]),
        ] {
            let graph = gemm(&[3, 4], Some((dims, data))).unwrap();
            let expected: Vec<f32> = (0..4).map(|i| 3.0 * data[i % data.len()]).collect();
            assert_eq!(gemm_bias(&graph), expected, "{dims:?}");
        }
        // One value a row of the batch, or one for each output of each: not one a column.
        for dims in [&[3, 1][..], &[4, 1], &[3, 4]] {
            let data = vec![1.0; dims.iter().product::<i64>() as usize];
            let Err(Error::Unsupported(message)) = gemm(&[3, 4], Some((dims, &data))) else {
                panic!("{dims:?}")
            };
            assert!(message.contains("Gemm_y"), "{message}");
        }
    }

    /// A Resize of x by scales of 2 on H and W.
    fn resize(opset: i64, attrs: &[Attr]) -> crate::Result<Graph> {
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 4, 4]);
        b.floats("s", &[4], &[1.0, 1.0, 2.0, 2.0]);
        b.floats("r", &[0], &[]);
        b.node("Resize", &["x", "r", "s"], &["y"], attrs);
        lowered(&b)
    }

    fn resize_of(graph: &Graph) -> (Interpolation, Coordinates, Option<Vec<i64>>) {
        let Op::Resize {
            interpolation,
            coordinates,
            axes,
        } = &graph.nodes[0].op
        else {
            panic!()
        };
        (*interpolation, *coordinates, axes.clone())
    }

    #[test]
    fn resize_modes_and_their_defaults() {
        use Coordinates as C;
        use Interpolation as I;
        let of = |opset, attrs: &[Attr]| resize_of(&resize(opset, attrs).unwrap());
        assert_eq!(of(11, &[]), (I::RoundPreferFloor, C::HalfPixel, None));
        let text = |name, value| Attr::Str(name, value);
        for (mode, interpolation) in [
            ("round_prefer_floor", I::RoundPreferFloor),
            ("round_prefer_ceil", I::RoundPreferCeil),
            ("floor", I::Floor),
            ("ceil", I::Ceil),
        ] {
            let attrs = [text("mode", "nearest"), text("nearest_mode", mode)];
            assert_eq!(of(13, &attrs).0, interpolation);
        }
        // The nearest mode says nothing about linear.
        let attrs = [text("mode", "linear"), text("nearest_mode", "floor")];
        assert_eq!(of(13, &attrs).0, I::Linear);
        for (name, coordinates) in [
            ("half_pixel", C::HalfPixel),
            ("half_pixel_symmetric", C::HalfPixelSymmetric),
            ("pytorch_half_pixel", C::PytorchHalfPixel),
            ("align_corners", C::AlignCorners),
            ("asymmetric", C::Asymmetric),
        ] {
            let attr = text("coordinate_transformation_mode", name);
            assert_eq!(of(19, &[attr]).1, coordinates);
        }
        let attrs = [
            Attr::Ints("axes", &[3, 2]),
            Attr::Int("antialias", 0),
            text("keep_aspect_ratio_policy", "stretch"),
            Attr::Int("exclude_outside", 0),
            Attr::Float("extrapolation_value", 3.0),
            Attr::Float("cubic_coeff_a", -0.5),
        ];
        assert_eq!(of(18, &attrs).2, Some(vec![3, 2]));
        // All the inputs are kept for the shape pass.
        let graph = resize(11, &[]).unwrap();
        assert_eq!(graph.nodes[0].inputs.len(), 3);
    }

    #[test]
    fn what_resize_cannot_do_is_unsupported_by_name() {
        let text = |name, value| Attr::Str(name, value);
        let mode = "coordinate_transformation_mode";
        for (opset, attr, what) in [
            (13, text("mode", "cubic"), "cubic"),
            (18, Attr::Int("antialias", 1), "antialias"),
            (13, text(mode, "tf_crop_and_resize"), "tf_crop_and_resize"),
            (
                11,
                text(mode, "tf_half_pixel_for_nn"),
                "tf_half_pixel_for_nn",
            ),
            (13, Attr::Int("exclude_outside", 1), "exclude_outside"),
            (
                18,
                text("keep_aspect_ratio_policy", "not_larger"),
                "not_larger",
            ),
            (
                18,
                text("keep_aspect_ratio_policy", "not_smaller"),
                "not_smaller",
            ),
        ] {
            unsupported_error(resize(opset, &[attr]), &["Resize_y", what]);
        }
        unsupported_error(resize(10, &[]), &["Resize_y", "operator set 10"]);
    }

    #[test]
    fn a_malformed_resize_is_an_error() {
        let text = |name, value| Attr::Str(name, value);
        for name in [
            "mode",
            "coordinate_transformation_mode",
            "nearest_mode",
            "keep_aspect_ratio_policy",
        ] {
            value_error(
                resize(19, &[text(name, "sideways")]),
                &["Resize_y", "sideways"],
            );
            value_error(
                resize(19, &[Attr::Bytes(name, &[0xff, 0xfe])]),
                &["Resize_y", name, "UTF-8"],
            );
            value_error(
                resize(19, &[Attr::Typed(2, &Attr::Int(name, 1))]),
                &["Resize_y", name, "type"],
            );
        }
        value_error(resize(9, &[]), &["Resize_y", "operator set 9"]);
        // Attributes and values that came later.
        for (opset, attr, what) in [
            (13, Attr::Ints("axes", &[2, 3]), "axes"),
            (17, Attr::Int("antialias", 0), "antialias"),
            (
                17,
                text("keep_aspect_ratio_policy", "stretch"),
                "keep_aspect_ratio_policy",
            ),
            (
                18,
                text("coordinate_transformation_mode", "half_pixel_symmetric"),
                "half_pixel_symmetric",
            ),
        ] {
            value_error(resize(opset, &[attr]), &["Resize_y", what]);
        }
        // Operator sets 11 and 12 have roi and scales, if only as empty names.
        let with = |opset, inputs: &[&str]| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 4, 4]);
            b.ints("z", &[4], &[1, 1, 4, 4]);
            b.node("Resize", inputs, &["y"], &[]);
            lowered(&b)
        };
        for opset in [11, 12] {
            value_error(with(opset, &["x"]), &["Resize_y", "inputs"]);
            value_error(with(opset, &["x", ""]), &["Resize_y", "inputs"]);
            assert!(with(opset, &["x", "", "", "z"]).is_ok());
        }
        assert!(with(13, &["x"]).is_ok());
        value_error(with(13, &["x", "", "", "z", "z"]), &["Resize_y", "inputs"]);
        value_error(with(13, &[]), &["Resize_y", "input"]);
    }

    /// `count` nodes on x that all take the one constant "w", of 2^18 floats. With `inside`, the
    /// constant and the nodes are those of a branch of an If.
    fn sharing(op: &str, count: usize, as_node: bool, inside: bool) -> crate::Result<Graph> {
        const SIZE: usize = 1 << 18;
        let dims: &[i64] = match op {
            "Conv" => &[64, 4096, 1, 1],
            "ConvTranspose" => &[4096, 64, 1, 1],
            "Gemm" => &[512, 512],
            _ => &[SIZE as i64],
        };
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y0", &[1]);
        let mut branch = ModelBuilder::new(13);
        branch.output("y0", &[1]);
        let holder = if inside { &mut branch } else { &mut b };
        if as_node {
            holder.constant("w", dims, 1, &vec![0; SIZE * 4]);
        } else {
            holder.floats("w", dims, &vec![0.0; SIZE]);
        }
        for index in 0..count {
            let inputs: &[&str] = match op {
                "BatchNormalization" => &["x", "w", "w", "w", "w"],
                _ => &["x", "w"],
            };
            holder.node(op, inputs, &[&format!("y{index}")], &[]);
        }
        if inside {
            let mut other = ModelBuilder::new(13);
            other.output("y0", &[1]);
            other.node("Identity", &["x"], &["y0"], &[]);
            b.bools("yes", &[], &[true]);
            let branches = [
                Attr::Graph("then_branch", &branch),
                Attr::Graph("else_branch", &other),
            ];
            b.node("If", &["yes"], &["y0"], &branches);
        }
        lowered(&b)
    }

    #[test]
    fn the_weights_nodes_take_from_shared_constants_are_bounded() {
        // 4 times the 2^18 floats of the file and 2^22 more are 20 times the constant.
        for (op, each) in [
            ("Conv", 1),
            ("ConvTranspose", 1),
            ("Gemm", 1),
            ("BatchNormalization", 4),
        ] {
            let most = 20 / each;
            for (as_node, inside) in [(false, false), (true, false), (false, true), (true, true)] {
                let graph = sharing(op, most, as_node, inside).unwrap();
                let nodes = match &graph.nodes[0].op {
                    Op::If { then_branch, .. } => &then_branch.nodes,
                    _ => &graph.nodes,
                };
                assert_eq!(nodes.len(), most);
                unsupported_error(
                    sharing(op, most + 1, as_node, inside),
                    &[&format!("{op}_y{most}"), "weights"],
                );
            }
        }
    }

    #[test]
    fn a_constant_has_exactly_one_value() {
        let constant = |attrs: &[Attr]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.node("Constant", &[], &["c"], attrs)
                .node("Pow", &["x", "c"], &["y"], &[]);
            lowered(&b)
        };
        let two = 2f32.to_le_bytes();
        let tensor = || Attr::Tensor("value", &[], 1, &two);
        let float = || Attr::Float("value_float", 3.0);
        for attrs in [
            [tensor(), float()],
            [float(), tensor()],
            [float(), Attr::Int("value_int", 3)],
            [Attr::Str("value_string", "a"), tensor()],
            [tensor(), tensor()],
        ] {
            value_error(constant(&attrs), &["Constant_c", "2 values"]);
        }
        // An attribute that gives no value is left alone, as on the other operators.
        for value in [tensor(), float()] {
            assert!(constant(&[Attr::Str("note", "a"), value]).is_ok());
        }
        value_error(constant(&[Attr::Str("note", "a")]), &["Constant_c"]);
    }

    #[test]
    fn a_clip_has_the_form_of_its_operator_set() {
        let of = |opset: i64, inputs: &[&str], attrs: &[Attr]| {
            let mut b = ModelBuilder::new(opset);
            b.input("x", &[1, 4]).output("y", &[1, 4]);
            b.floats("one", &[1, 1], &[1.0])
                .floats("two", &[2], &[1.0, 2.0])
                .floats("none", &[0], &[]);
            b.node("Clip", inputs, &["y"], attrs);
            lowered(&b)
        };
        assert!(of(10, &["x"], &[Attr::Float("min", 0.0)]).is_ok());
        value_error(of(10, &["x", "one"], &[]), &["Clip_y", "inputs"]);
        assert!(of(11, &["x", "one", "one"], &[]).is_ok());
        assert!(of(11, &["x", "", "one"], &[]).is_ok());
        value_error(of(11, &["x", "", "one", ""], &[]), &["Clip_y", "inputs"]);
        for name in ["min", "max"] {
            value_error(
                of(11, &["x"], &[Attr::Float(name, 0.0)]),
                &["Clip_y", name, "operator set 11"],
            );
        }
        for bound in ["two", "none"] {
            value_error(of(11, &["x", bound], &[]), &["Clip_y", "min", "one"]);
            value_error(of(11, &["x", "", bound], &[]), &["Clip_y", "max", "one"]);
        }
    }

    #[test]
    fn every_operator_but_concat_refuses_surplus_inputs() {
        for op in SUPPORTED {
            // More than any of them takes.
            let attrs = [Attr::Int("axis", 0), Attr::Str("equation", "")];
            let result = with_inputs(19, op, 6, &attrs);
            match *op {
                "Concat" | "Max" | "Min" | "Sum" | "Mean" => assert!(result.is_ok()),
                // As many as its equation says, which the shape pass reads.
                "Einsum" => assert!(result.is_ok()),
                _ => value_error(result, &[&format!("{op}_y"), "inputs"]),
            }
        }
        for (opset, op, most) in [
            (13, "Relu", 1),
            (13, "Sigmoid", 1),
            (13, "HardSigmoid", 1),
            (14, "HardSwish", 1),
            (13, "LeakyRelu", 1),
            (13, "Elu", 1),
            (13, "Tanh", 1),
            (13, "Sqrt", 1),
            (13, "Exp", 1),
            (13, "MaxPool", 1),
            (13, "AveragePool", 1),
            (13, "GlobalAveragePool", 1),
            (13, "Flatten", 1),
            (13, "Identity", 1),
            (13, "Shape", 1),
            (13, "Reshape", 2),
            (11, "Dropout", 1),
            (12, "Dropout", 2),
        ] {
            let kernel = [Attr::Ints("kernel_shape", &[1, 1])];
            let attrs: &[Attr] = match op {
                "MaxPool" | "AveragePool" => &kernel,
                _ => &[],
            };
            assert!(with_inputs(opset, op, most, attrs).is_ok(), "{op} {opset}");
            // The third of a Dropout is its training_mode.
            let more = if (op, opset) == ("Dropout", 12) {
                4
            } else {
                most + 1
            };
            value_error(
                with_inputs(opset, op, more, attrs),
                &[&format!("{op}_y"), "inputs"],
            );
        }
    }

    #[test]
    fn a_node_without_a_name_is_called_by_its_operator_and_output() {
        let of = |op: &str, inputs: &[&str], outputs: &[&str]| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[4]).output("y", &[4]);
            b.unnamed(op, inputs, outputs, &[]);
            lowered(&b)
        };
        assert_eq!(of("Relu", &["x"], &["y"]).unwrap().nodes[0].name, "Relu:y");
        value_error(of("Relu", &["x", "x"], &["y"]), &["\"Relu:y\""]);
        value_error(of("Constant", &[], &["y"]), &["\"Constant:y\""]);
        unsupported_error(of("Det", &["x"], &["y"]), &["nodes Det:y"]);
        // The first that is not omitted.
        let graph = of("Split", &["x"], &["", "y"]).unwrap();
        assert_eq!(graph.nodes[0].name, "Split:y part 1");
    }

    #[test]
    fn the_name_of_a_split_is_not_repeated_at_any_length() {
        // Repeated whole, a name of 100 KB for 10000 outputs would take 1 GB.
        let long = "\u{e9}".repeat(1000);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[3]).output("o1", &[1]);
        b.node("Split", &["x"], &[&long, "o1", "o2"], &[]);
        let graph = lowered(&b).unwrap();
        for (part, node) in graph.nodes.iter().enumerate() {
            assert!(node.name.len() < 600, "{}", node.name.len());
            assert!(node.name.starts_with("Split_\u{e9}"));
            assert!(node.name.ends_with(&format!(" part {part}")));
        }
    }

    #[test]
    fn a_long_node_name_is_cut() {
        let long = "n".repeat(1000);
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output(&long, &[1]);
        b.node("Relu", &["x"], &[&long], &[]);
        let graph = lowered(&b).unwrap();
        assert_eq!(graph.nodes[0].name.len(), 203);
        assert!(graph.nodes[0].name.ends_with("n..."));
        // The value keeps its own: it is what the caller asks for.
        assert_eq!(graph.values[graph.outputs[0]].name, long);
    }
}
