//! ONNX vision models on compute shaders (spec docs/superpowers/specs/2026-12-22-onnx-design.md).
//!
//! A model is compiled for fixed shapes into generated WGSL kernels, recorded once.
//! Inputs and outputs are ordinary buffers of 32-bit floats in ONNX order, so a model runs
//! between an application's own passes with no copy through the CPU.
//!
//! ```no_run
//! use compushady::*;
//! use compushady::onnx::{Model, Options, Session};
//! let device = Device::best(BackendKind::platform_default())?;
//! let model = Model::load(&std::fs::read("resnet50.onnx").unwrap())?;
//! let session = Session::new(&device, &model, Options::default().shape("data", [1, 3, 224, 224]))?;
//! // fill session.input("data")?.buffer(), then:
//! session.run()?.wait()?;
//! // read session.outputs().next().unwrap().1.buffer()
//! # Ok::<(), compushady::Error>(())
//! ```
//!
//! Supported so far: opsets 7 to 29, static shapes, 32-bit floats, and the
//! operators of classification networks: Conv, ConvTranspose, MaxPool, AveragePool,
//! GlobalAveragePool, Gemm, Add, Sub, Mul, Div, Pow, Relu, Clip, Sigmoid, HardSigmoid, HardSwish,
//! LeakyRelu, Tanh, Sqrt, Exp, Concat, Transpose, Slice, Split, Expand, Squeeze, Unsqueeze,
//! BatchNormalization after a Conv or ConvTranspose, Reshape, Flatten, Dropout, Identity,
//! MatMul, ReduceMean and Softmax. Of these:
//!
//! - Conv, ConvTranspose and the pools take a batch size of 1 only;
//! - ConvTranspose takes no `output_shape`;
//! - what one thread of the GPU walks is at most 1048576 values: a Softmax line, a ReduceMean
//!   block, a GlobalAveragePool plane, the inner size of a MatMul, the columns of a Gemm.
//!
//! Shape, Gather and Constant work only as shape arithmetic or constants, and the shapes, axes
//! and sizes the other operators take as inputs must be constants.
//! [`Session::new`] lists every operator of a model that is not supported, except for a model
//! with NonMaxSuppression: that error only says to export the model without it.
//!
//! The `onnx` feature turns on `naga`, which reads the kernels' WGSL. On D3D12 they then go
//! through DXC and on Metal through SPIRV-Cross: with `default-features = false`, enable `dxc`
//! or `spirv-cross` beside the backend. Vulkan needs neither.

mod graph;
mod kernels;
mod passes;
mod proto;
mod session;
#[doc(hidden)]
pub mod testing;
mod view;

pub use session::{Options, Session, Tensor};

use crate::Result;

/// One dimension of a model's input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(usize),
    /// Left open by the model (a batch size, an image size): its name there, or `?`.
    Free(String),
}

/// The type of a tensor's elements in a file. [`Session`] takes only [`Float32`](Self::Float32)
/// inputs and outputs. It displays as ONNX's own name: `float`, `float16`, `int64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ElementType {
    Float32,
    Float64,
    Float16,
    BFloat16,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Bool,
    String,
    /// Another type, by its number in ONNX's `TensorProto.DataType`. 0 is a type the file does
    /// not give, or a value that is no tensor.
    Other(i32),
}

impl ElementType {
    pub(crate) fn from_onnx(number: i32) -> ElementType {
        match number {
            proto::FLOAT => ElementType::Float32,
            2 => ElementType::Uint8,
            3 => ElementType::Int8,
            4 => ElementType::Uint16,
            5 => ElementType::Int16,
            proto::INT32 => ElementType::Int32,
            proto::INT64 => ElementType::Int64,
            8 => ElementType::String,
            proto::BOOL => ElementType::Bool,
            10 => ElementType::Float16,
            11 => ElementType::Float64,
            12 => ElementType::Uint32,
            13 => ElementType::Uint64,
            16 => ElementType::BFloat16,
            other => ElementType::Other(other),
        }
    }
}

impl std::fmt::Display for ElementType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ElementType::Float32 => "float",
            ElementType::Float64 => "double",
            ElementType::Float16 => "float16",
            ElementType::BFloat16 => "bfloat16",
            ElementType::Int8 => "int8",
            ElementType::Int16 => "int16",
            ElementType::Int32 => "int32",
            ElementType::Int64 => "int64",
            ElementType::Uint8 => "uint8",
            ElementType::Uint16 => "uint16",
            ElementType::Uint32 => "uint32",
            ElementType::Uint64 => "uint64",
            ElementType::Bool => "bool",
            ElementType::String => "string",
            ElementType::Other(0) => "undefined",
            ElementType::Other(number) => return write!(f, "type {number}"),
        })
    }
}

/// What the file says of an input or an output of the model.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValueInfo {
    /// The name [`Options::shape`], [`Session::input`] and [`Session::output`] take.
    pub name: String,
    pub element_type: ElementType,
    /// The dimensions in ONNX order, none for a scalar. `None` when the file gives no shape: an
    /// input then needs one in [`Options`].
    pub shape: Option<Vec<Dim>>,
}

/// An operator a model uses.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Operator {
    /// ONNX's name for it (`Conv`), after its domain when that is not ONNX's own
    /// (`com.microsoft.Gelu`).
    pub name: String,
    /// The version of its operator set the model asks for; 0 when the file does not give it.
    pub opset: i64,
    /// How many nodes of the model are this operator.
    pub count: usize,
}

/// A parsed ONNX file. It belongs to no device: [`Session`] compiles it for one.
pub struct Model {
    pub(crate) bytes: Vec<u8>,
    inputs: Vec<ValueInfo>,
    outputs: Vec<ValueInfo>,
    operators: Vec<Operator>,
}

pub(crate) fn info(value: &proto::ValueInfoProto) -> ValueInfo {
    let shape = value.dims.as_ref().map(|dims| {
        dims.iter()
            .map(|d| match d {
                proto::DimProto::Value(v) if *v > 0 => {
                    usize::try_from(*v).map_or_else(|_| Dim::Free("?".into()), Dim::Fixed)
                }
                proto::DimProto::Param(name) => Dim::Free(name.to_string()),
                _ => Dim::Free("?".into()),
            })
            .collect()
    });
    ValueInfo {
        name: value.name.to_string(),
        element_type: ElementType::from_onnx(value.elem_type),
        shape,
    }
}

impl Model {
    /// Reads the contents of a `.onnx` file. Operators and element types are checked later, by
    /// [`Session::new`]: a model it refuses can still be described.
    pub fn load(bytes: &[u8]) -> Result<Model> {
        let parsed = proto::parse_model(bytes)?;
        let constants: std::collections::HashSet<&str> =
            parsed.graph.initializers.iter().map(|t| t.name).collect();
        // Old exporters list the initializers among the inputs.
        let inputs = parsed
            .graph
            .inputs
            .iter()
            .filter(|i| !constants.contains(i.name))
            .map(info)
            .collect();
        let outputs = parsed.graph.outputs.iter().map(info).collect();
        let mut counts = std::collections::BTreeMap::new();
        for node in &parsed.graph.nodes {
            *counts.entry(parsed.operator(node)).or_insert(0) += 1;
        }
        Ok(Model {
            bytes: bytes.to_vec(),
            inputs,
            outputs,
            operators: counts
                .into_iter()
                .map(|((name, opset), count)| Operator { name, opset, count })
                .collect(),
        })
    }

    /// The inputs the caller fills, in the file's order: not the weights, which old files list too.
    pub fn inputs(&self) -> &[ValueInfo] {
        &self.inputs
    }

    /// The outputs, in the file's order.
    pub fn outputs(&self) -> &[ValueInfo] {
        &self.outputs
    }

    /// The operators the model uses, sorted by name, whether they are supported or not.
    pub fn operators(&self) -> &[Operator] {
        &self.operators
    }
}
