//! ONNX vision models on compute shaders (spec docs/superpowers/specs/2026-12-22-onnx-design.md).
//!
//! A model is compiled for fixed shapes: one generated WGSL kernel per node, recorded once.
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
//! Supported so far: static shapes, batch size 1, and the operators of classification
//! networks (Conv, MaxPool, AveragePool, GlobalAveragePool, Gemm, Add, Relu, Clip, Concat,
//! BatchNormalization after a Conv, Reshape, Flatten, Dropout, Identity, Softmax).
//! Shape, Gather, Unsqueeze and Constant work only as shape arithmetic or constants.
//! `Session::new` lists every operator of a model that is not.

mod graph;
mod kernels;
mod passes;
mod proto;
mod session;
#[doc(hidden)]
pub mod testing;

pub use session::{Options, Session, Tensor};

use crate::Result;

/// One dimension of a model's input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(usize),
    /// Left open by the model (a batch size, an image size): its name there, or `?`.
    Free(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueInfo {
    pub name: String,
    pub shape: Vec<Dim>,
}

/// A parsed ONNX file. It belongs to no device: [`Session`] compiles it for one.
pub struct Model {
    pub(crate) bytes: Vec<u8>,
    inputs: Vec<ValueInfo>,
    outputs: Vec<ValueInfo>,
    operators: Vec<(String, usize)>,
}

pub(crate) fn info(value: &proto::ValueInfoProto) -> ValueInfo {
    let shape = value
        .dims
        .iter()
        .map(|d| match d {
            proto::DimProto::Value(v) if *v > 0 => {
                usize::try_from(*v).map_or_else(|_| Dim::Free("?".into()), Dim::Fixed)
            }
            proto::DimProto::Param(name) => Dim::Free(name.to_string()),
            _ => Dim::Free("?".into()),
        })
        .collect();
    ValueInfo {
        name: value.name.to_string(),
        shape,
    }
}

impl Model {
    /// Reads the contents of a `.onnx` file. Operators are checked later, by `Session::new`.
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
            *counts.entry(node.op_type.to_string()).or_insert(0) += 1;
        }
        Ok(Model {
            bytes: bytes.to_vec(),
            inputs,
            outputs,
            operators: counts.into_iter().collect(),
        })
    }

    pub fn inputs(&self) -> &[ValueInfo] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[ValueInfo] {
        &self.outputs
    }

    /// The operators the model uses and how many nodes of each, by name.
    pub fn operators(&self) -> &[(String, usize)] {
        &self.operators
    }
}
