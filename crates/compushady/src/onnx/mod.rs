//! ONNX vision models on compute shaders (spec docs/superpowers/specs/2026-12-22-onnx-design.md).
//!
//! A model is compiled for fixed shapes: one generated WGSL kernel per node, recorded once.

mod proto;

#[doc(hidden)]
pub mod testing;
