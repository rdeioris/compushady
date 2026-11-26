//! Shader compilers for compushady.
//!
//! Every function produces a [`ShaderBlob`] for a backend's [`ShaderBinaryType`]; resources follow
//! compushady's binding model (CBV `b#`, SRV `t#`, UAV `u#`, sampler `s#`).

#[cfg(feature = "dxc")]
pub mod dxc;
#[cfg(feature = "naga")]
pub mod naga_compile;

use compushady::{ShaderBinaryType, ShaderBlob};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Error {
    /// Compilation failed (the message is the compiler's).
    #[error("{0}")]
    Compiler(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, Error>;

fn unsupported(lang: &str, target: ShaderBinaryType) -> Error {
    Error::Unsupported(format!("{lang} to {target:?} is not available in this build yet"))
}

/// Compile HLSL. `target` is a DXC profile (default in the Python API: `cs_6_0`).
#[cfg(feature = "dxc")]
pub fn hlsl(source: &str, entry_point: &str, target: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    let output = match binary_type {
        ShaderBinaryType::Dxil => dxc::DxcOutput::Dxil,
        ShaderBinaryType::Spirv => dxc::DxcOutput::Spirv,
        other => return Err(unsupported("HLSL", other)),
    };
    let code = dxc::compile(source, entry_point, target, output, &[])?;
    Ok(ShaderBlob { binary_type, code, entry_point: Some(entry_point.to_string()), workgroup_size: [0; 3] })
}

#[cfg(feature = "naga")]
fn from_module(mut module: naga::Module, entry_point: &str, binary_type: ShaderBinaryType, lang: &str) -> Result<ShaderBlob> {
    naga_compile::remap_to_compushady(&mut module);
    match binary_type {
        ShaderBinaryType::Spirv => {
            let (code, entry, workgroup_size) = naga_compile::to_spirv(&module, entry_point)?;
            Ok(ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size })
        }
        #[cfg(feature = "dxc")]
        ShaderBinaryType::Dxil => {
            let (hlsl, entry, workgroup_size) = naga_compile::to_hlsl(&module, entry_point)?;
            let code = dxc::compile(&hlsl, &entry, "cs_6_0", dxc::DxcOutput::Dxil, &[])?;
            Ok(ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size })
        }
        other => Err(unsupported(lang, other)),
    }
}

/// Compile WGSL.
#[cfg(feature = "naga")]
pub fn wgsl(source: &str, entry_point: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    from_module(naga_compile::parse_wgsl(source)?, entry_point, binary_type, "WGSL")
}

/// Compile a GLSL compute shader.
#[cfg(feature = "naga")]
pub fn glsl(source: &str, entry_point: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    from_module(naga_compile::parse_glsl(source)?, entry_point, binary_type, "GLSL")
}

/// Wrap precompiled SPIR-V (bindings must already follow compushady's model).
pub fn spirv(code: Vec<u8>) -> ShaderBlob {
    ShaderBlob::spirv(code)
}
