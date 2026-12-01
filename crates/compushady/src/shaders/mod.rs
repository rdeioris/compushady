//! Shaders: HLSL (DXC), WGSL and GLSL (naga), MSL and precompiled blobs.
//!
//! The usual entry points return a [`Shader`]: the source, compiled for a device when a
//! pipeline is created (and cached per binary format), so one `Shader` works on every backend:
//!
//! ```no_run
//! # use compushady::*;
//! # let device = Device::best(BackendKind::platform_default())?;
//! # let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM))?;
//! let shader = shaders::hlsl("RWTexture2D<float4> t : register(u0); [numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) { t[id.xy] = 1; }", "main", "cs_6_0");
//! let compute = device.create_compute(&shader, ComputeDesc { uav: &[&target], ..Default::default() })?;
//! # Ok::<(), compushady::Error>(())
//! ```
//!
//! [`Shader::compile`] (or `compile_hlsl` & co.) compiles eagerly, for a given
//! [`ShaderBinaryType`]: to catch errors early, or offline (build scripts) where there is no
//! device. Resources follow compushady's binding model (CBV `b#`, SRV `t#`, UAV `u#`, sampler
//! `s#`; WGSL/GLSL resources are assigned to those slots in binding order).
//!
//! [`hlsl_with`] (and `compile_hlsl_with`, `reflect_hlsl_with`) take [`CompileOptions`]:
//! preprocessor defines, an `#include` resolver, the main file's name for diagnostics, and DXC
//! flags (HLSL version, 16-bit types, optimisation, debug info, warnings as errors, row-major
//! matrices, SPIR-V target). `CompileOptions::default()` is exactly the compile without options.

#[cfg(feature = "dxc")]
pub mod dxc;
#[cfg(feature = "naga")]
pub mod naga_compile;
mod reflect;
mod diagnostics;
pub use diagnostics::{Diagnostic, Severity};
#[allow(unused_imports)]
pub(crate) use diagnostics::{SOURCE_NAME, msl_error, normalize_include_path, shader_error};
#[cfg(feature = "naga")]
pub(crate) use diagnostics::naga_diagnostic;
mod options;
pub use options::{CompileOptions, IncludeDir, IncludeMap, IncludeResolver, Optimization, SpirvEnv};
pub use reflect::{Reflection, ResolvedBindings, ShaderBinding, reflect_spirv};
#[cfg(feature = "spirv-cross")]
pub mod spirv_cross_compile;
#[cfg(all(feature = "dxc", feature = "spirv-cross"))]
pub(crate) mod rt_emulation;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::{Error, Result, ShaderBinaryType, ShaderBlob};

#[allow(dead_code)]
fn unsupported(lang: &str, target: ShaderBinaryType) -> Error {
    Error::Unsupported(format!("{lang} to {target:?} (not available in this build)"))
}

#[derive(Debug, Clone)]
enum Source {
    Hlsl { source: String, entry_point: String, profile: String, options: CompileOptions },
    Wgsl { source: String, entry_point: String },
    Glsl { source: String, entry_point: String },
    /// Already compiled (or MSL source): used as is, for its own binary format only.
    Blob(ShaderBlob),
}

/// A shader as written: compiled for each device's binary format when first needed.
#[derive(Clone)]
pub struct Shader {
    source: Arc<Source>,
    cache: Arc<Mutex<HashMap<ShaderBinaryType, Arc<ShaderBlob>>>>,
    reflection: Arc<Mutex<Option<Arc<Reflection>>>>,
    /// Compiles done for this shader (tests check each target compiles once).
    compiles: Arc<AtomicUsize>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match &*self.source {
            Source::Hlsl { entry_point, profile, .. } => format!("HLSL {entry_point} ({profile})"),
            Source::Wgsl { entry_point, .. } => format!("WGSL {entry_point}"),
            Source::Glsl { entry_point, .. } => format!("GLSL {entry_point}"),
            Source::Blob(b) => format!("{:?} blob", b.binary_type),
        };
        f.debug_struct("Shader").field("source", &kind).finish()
    }
}

impl Shader {
    fn new(source: Source) -> Self {
        Self { source: Arc::new(source), cache: Arc::default(), reflection: Arc::default(), compiles: Arc::default() }
    }

    /// How many times this shader was compiled (once per binary type it was needed for).
    #[doc(hidden)]
    pub fn compile_count(&self) -> usize {
        self.compiles.load(Ordering::Relaxed)
    }

    /// The resources the shader uses, by name (computed once). HLSL is reflected from its
    /// SPIR-V compilation, WGSL/GLSL from naga; precompiled blobs only when they are SPIR-V.
    pub fn reflect(&self) -> Result<Arc<Reflection>> {
        if let Some(r) = self.reflection.lock().unwrap().clone() {
            return Ok(r);
        }
        let r = Arc::new(match &*self.source {
            Source::Hlsl { .. } => reflect_spirv(&self.compile(ShaderBinaryType::Spirv)?.code)?,
            Source::Wgsl { source, .. } => reflect_wgsl(source)?,
            Source::Glsl { source, .. } => reflect_glsl(source)?,
            Source::Blob(b) => b.reflect()?,
        });
        *self.reflection.lock().unwrap() = Some(r.clone());
        Ok(r)
    }

    /// The compiled blob for `target`, compiling it on first use.
    pub fn compile(&self, target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        if let Some(blob) = self.cache.lock().unwrap().get(&target) {
            return Ok(blob.clone());
        }
        let blob = Arc::new(match &*self.source {
            Source::Hlsl { source, entry_point, profile, options } => compile_hlsl_with(source, entry_point, profile, options, target)?,
            Source::Wgsl { source, entry_point } => compile_wgsl(source, entry_point, target)?,
            Source::Glsl { source, entry_point } => compile_glsl(source, entry_point, target)?,
            Source::Blob(b) if b.binary_type == target => b.clone(),
            Source::Blob(b) => {
                return Err(Error::Value(format!("this shader is a precompiled {:?} blob; the device needs {target:?}", b.binary_type)));
            }
        });
        if !matches!(&*self.source, Source::Blob(_)) {
            self.compiles.fetch_add(1, Ordering::Relaxed);
        }
        self.cache.lock().unwrap().insert(target, blob.clone());
        Ok(blob)
    }
}

impl From<ShaderBlob> for Shader {
    fn from(blob: ShaderBlob) -> Self {
        Shader::new(Source::Blob(blob))
    }
}

/// Anything a pipeline can be created from: a [`Shader`] (compiled for the device) or a
/// precompiled [`ShaderBlob`] (used as is).
pub trait ShaderSource {
    fn blob_for(&self, target: ShaderBinaryType) -> Result<Arc<ShaderBlob>>;
    /// The resources by name, for named bindings.
    fn reflection(&self) -> Result<Arc<Reflection>>;
}

impl ShaderSource for Shader {
    fn blob_for(&self, target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        self.compile(target)
    }
    fn reflection(&self) -> Result<Arc<Reflection>> {
        self.reflect()
    }
}

impl ShaderSource for ShaderBlob {
    fn blob_for(&self, _target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        // A backend that cannot take this format reports it at pipeline creation.
        Ok(Arc::new(self.clone()))
    }
    fn reflection(&self) -> Result<Arc<Reflection>> {
        self.reflect().map(Arc::new)
    }
}

impl ShaderBlob {
    /// The resources by name of a SPIR-V blob (other formats carry no names: use a [`Shader`]).
    pub fn reflect(&self) -> Result<Reflection> {
        match self.binary_type {
            ShaderBinaryType::Spirv => reflect_spirv(&self.code),
            other => Err(Error::Unsupported(format!(
                "resource names of a precompiled {other:?} blob: compile from source (compushady::shaders) or use SPIR-V"
            ))),
        }
    }

    /// The code needs 16-bit shader types (`Capabilities::shader_16bit`): SPIR-V declaring a
    /// 16-bit capability, or DXIL whose feature flags ask for native 16-bit ops. MSL is not
    /// checked (Metal always has them).
    pub(crate) fn uses_16bit_types(&self) -> bool {
        match self.binary_type {
            ShaderBinaryType::Spirv => spirv_uses_16bit(&self.code),
            ShaderBinaryType::Dxil => dxil_uses_16bit(&self.code),
            _ => false,
        }
    }
}

/// Spec §3.4: a blob needing 16-bit types on a device without them is `Error::Unsupported`.
pub(crate) fn check_16bit(blob: &ShaderBlob, capabilities: &crate::Capabilities, device: &str) -> Result<()> {
    if blob.uses_16bit_types() && !capabilities.shader_16bit {
        return Err(Error::Unsupported(format!("16-bit shader types (enable_16bit_types) on {device}")));
    }
    Ok(())
}

/// OpCapability Float16, Int16, StorageBuffer16BitAccess, UniformAndStorageBuffer16BitAccess,
/// StoragePushConstant16 or StorageInputOutput16.
fn spirv_uses_16bit(code: &[u8]) -> bool {
    const CAPABILITIES: [u32; 6] = [9, 22, 4433, 4434, 4435, 4436];
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut i = 5;
    while i < words.len() {
        let (count, opcode) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if count == 0 {
            return false;
        }
        if opcode == 17 && words.get(i + 1).is_some_and(|c| CAPABILITIES.contains(c)) {
            return true;
        }
        i += count;
    }
    false
}

/// The DXIL container's SFI0 part has D3D_SHADER_REQUIRES_NATIVE_16BIT_OPS (0x40000).
fn dxil_uses_16bit(code: &[u8]) -> bool {
    const NATIVE_16BIT_OPS: u64 = 0x40000;
    let u32_at = |o: usize| code.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    if code.get(0..4) != Some(b"DXBC") {
        return false;
    }
    let Some(parts) = u32_at(28) else { return false };
    (0..parts).filter_map(|p| u32_at(32 + p * 4)).any(|o| {
        code.get(o..o + 4) == Some(b"SFI0") && code.get(o + 8..o + 16).is_some_and(|f| u64::from_le_bytes(f.try_into().unwrap()) & NATIVE_16BIT_OPS != 0)
    })
}

/// The resources of HLSL source by name (compiled to SPIR-V to read them).
pub fn reflect_hlsl(source: &str, entry_point: &str, profile: &str) -> Result<Reflection> {
    reflect_hlsl_with(source, entry_point, profile, &CompileOptions::default())
}

/// [`reflect_hlsl`] with `options`: names behind an `#ifdef` reflect as compiled.
pub fn reflect_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection> {
    reflect_spirv(&compile_hlsl_with(source, entry_point, profile, options, ShaderBinaryType::Spirv)?.code)
}

/// The resources of WGSL source by name.
pub fn reflect_wgsl(source: &str) -> Result<Reflection> {
    #[cfg(feature = "naga")]
    {
        let mut module = naga_compile::parse_wgsl(source)?;
        naga_compile::remap_to_compushady(&mut module);
        Ok(reflect::reflect_naga(&module))
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = source;
        Err(Error::Unsupported("WGSL reflection (naga feature)".into()))
    }
}

/// The resources of GLSL source by name.
pub fn reflect_glsl(source: &str) -> Result<Reflection> {
    #[cfg(feature = "naga")]
    {
        let mut module = naga_compile::parse_glsl(source)?;
        naga_compile::remap_to_compushady(&mut module);
        Ok(reflect::reflect_naga(&module))
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = source;
        Err(Error::Unsupported("GLSL reflection (naga feature)".into()))
    }
}

/// HLSL source: `profile` is a DXC target such as `cs_6_0` (stage and shader model).
pub fn hlsl(source: impl Into<String>, entry_point: &str, profile: &str) -> Shader {
    hlsl_with(source, entry_point, profile, CompileOptions::default())
}

/// HLSL source compiled with `options` (defines, includes, flags). The options belong to the
/// shader: its per-target cache and its reflection both use them.
pub fn hlsl_with(source: impl Into<String>, entry_point: &str, profile: &str, options: CompileOptions) -> Shader {
    Shader::new(Source::Hlsl { source: source.into(), entry_point: entry_point.into(), profile: profile.into(), options })
}

/// WGSL source.
pub fn wgsl(source: impl Into<String>, entry_point: &str) -> Shader {
    Shader::new(Source::Wgsl { source: source.into(), entry_point: entry_point.into() })
}

/// GLSL compute shader source.
pub fn glsl(source: impl Into<String>, entry_point: &str) -> Shader {
    Shader::new(Source::Glsl { source: source.into(), entry_point: entry_point.into() })
}

/// Metal Shading Language source (Metal only); `workgroup_size` is its threadgroup size.
pub fn msl(source: impl Into<String>, entry_point: &str, workgroup_size: [u32; 3]) -> Shader {
    let source: String = source.into();
    Shader::from(ShaderBlob { binary_type: ShaderBinaryType::Msl, code: source.into_bytes(), entry_point: Some(entry_point.into()), workgroup_size })
}

/// Precompiled SPIR-V (bindings in compushady's model).
pub fn spirv(code: Vec<u8>) -> Shader {
    Shader::from(ShaderBlob::spirv(code))
}

// ---------------------------------------------------------------- eager compilation

/// Compile HLSL for `binary_type` now.
pub fn compile_hlsl(source: &str, entry_point: &str, profile: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    compile_hlsl_with(source, entry_point, profile, &CompileOptions::default(), binary_type)
}

/// Compile HLSL for `binary_type` now, with `options`.
pub fn compile_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    #[cfg(feature = "dxc")]
    {
        let output = match binary_type {
            ShaderBinaryType::Dxil => dxc::DxcOutput::Dxil,
            ShaderBinaryType::Spirv => dxc::DxcOutput::Spirv,
            // MSL and GLSL: through SPIR-V and SPIRV-Cross (as the legacy module did).
            // Ray tracing libraries on Metal: kept as HLSL, the RayTracer rewrites them.
            #[cfg(feature = "spirv-cross")]
            ShaderBinaryType::Msl if profile.starts_with("lib_") => return rt_emulation::library_blob(source, profile, options),
            // MSL output exists for compute, vertex, pixel, amplification and mesh shaders (Metal
            // Rasterizer), GLSL for compute shaders only: other stages would fail deep in
            // SPIRV-Cross with a confusing message.
            #[cfg(feature = "spirv-cross")]
            ShaderBinaryType::Msl | ShaderBinaryType::Glsl
                if !(profile.starts_with("cs_")
                    || (binary_type == ShaderBinaryType::Msl && ["vs_", "ps_", "as_", "ms_"].iter().any(|p| profile.starts_with(p)))) =>
            {
                return Err(Error::Unsupported(format!(
                    "HLSL {profile} shaders for {binary_type:?} (compute shaders, and vertex/pixel/amplification/mesh shaders for MSL)"
                )));
            }
            #[cfg(feature = "spirv-cross")]
            ShaderBinaryType::Msl | ShaderBinaryType::Glsl => {
                let spirv = dxc::compile_with_options(source, entry_point, profile, dxc::DxcOutput::SpirvInferredFormats, &[], options)?;
                return from_spirv(spirv, binary_type, "HLSL");
            }
            other => return Err(unsupported("HLSL", other)),
        };
        let code = dxc::compile_with_options(source, entry_point, profile, output, &[], options)?;
        let entry_point = (!profile.starts_with("lib_")).then(|| entry_point.to_string());
        Ok(ShaderBlob { binary_type, code, entry_point, workgroup_size: [0; 3] })
    }
    #[cfg(not(feature = "dxc"))]
    {
        let _ = (source, entry_point, profile, options);
        Err(unsupported("HLSL", binary_type))
    }
}

/// Compile WGSL for `binary_type` now.
pub fn compile_wgsl(source: &str, entry_point: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    #[cfg(feature = "naga")]
    {
        from_module(naga_compile::parse_wgsl(source)?, entry_point, binary_type, "WGSL")
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = (source, entry_point);
        Err(unsupported("WGSL", binary_type))
    }
}

/// Compile a GLSL compute shader for `binary_type` now.
pub fn compile_glsl(source: &str, entry_point: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    #[cfg(feature = "naga")]
    {
        from_module(naga_compile::parse_glsl(source)?, entry_point, binary_type, "GLSL")
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = (source, entry_point);
        Err(unsupported("GLSL", binary_type))
    }
}

/// SPIR-V in compushady's binding model to MSL (with entry point and threadgroup size) or GLSL.
#[cfg(feature = "spirv-cross")]
fn from_spirv(spirv: Vec<u8>, binary_type: ShaderBinaryType, lang: &str) -> Result<ShaderBlob> {
    match binary_type {
        ShaderBinaryType::Msl => {
            let (msl, entry, workgroup_size) = spirv_cross_compile::to_msl(&spirv)?;
            Ok(ShaderBlob { binary_type, code: msl.into_bytes(), entry_point: Some(entry), workgroup_size })
        }
        ShaderBinaryType::Glsl => {
            let glsl = spirv_cross_compile::to_glsl(&spirv)?;
            Ok(ShaderBlob { binary_type, code: glsl.into_bytes(), entry_point: None, workgroup_size: [0; 3] })
        }
        other => Err(unsupported(lang, other)),
    }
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
            let profile = naga_compile::hlsl_profile(&module, entry_point)?;
            let code = dxc::compile(&hlsl, &entry, profile, dxc::DxcOutput::Dxil, &[])?;
            Ok(ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size })
        }
        #[cfg(feature = "spirv-cross")]
        ShaderBinaryType::Msl | ShaderBinaryType::Glsl => {
            let (spirv, _, _) = naga_compile::to_spirv(&module, entry_point)?;
            from_spirv(spirv, binary_type, lang)
        }
        other => Err(unsupported(lang, other)),
    }
}

#[cfg(all(test, feature = "dxc"))]
mod tests {
    use super::*;

    const HALF: &str = "struct Half2 { float16_t2 v; };
RWStructuredBuffer<Half2> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0].v = float16_t2(0.5, 1.5); }
";
    const FLOAT: &str = "RWStructuredBuffer<float> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = 0.5; }
";

    #[test]
    fn sixteen_bit_blobs_are_detected() {
        if !dxc::available() {
            return;
        }
        let half = CompileOptions::default().enable_16bit_types();
        let mut types = vec![ShaderBinaryType::Spirv];
        if cfg!(windows) {
            types.push(ShaderBinaryType::Dxil);
        }
        for t in types {
            assert!(compile_hlsl_with(HALF, "main", "cs_6_2", &half, t).unwrap().uses_16bit_types(), "{t:?}");
            assert!(!compile_hlsl_with(FLOAT, "main", "cs_6_2", &half, t).unwrap().uses_16bit_types(), "{t:?}");
            assert!(!compile_hlsl(FLOAT, "main", "cs_6_0", t).unwrap().uses_16bit_types(), "{t:?}");
        }
    }

    #[test]
    fn sixteen_bit_blobs_need_the_capability() {
        if !dxc::available() {
            return;
        }
        let blob = compile_hlsl_with(HALF, "main", "cs_6_2", &CompileOptions::default().enable_16bit_types(), ShaderBinaryType::Spirv).unwrap();
        let without = crate::Capabilities::default();
        let with = crate::Capabilities { shader_16bit: true, ..Default::default() };
        assert!(matches!(check_16bit(&blob, &without, "test"), Err(Error::Unsupported(m)) if m.contains("16-bit")));
        check_16bit(&blob, &with, "test").unwrap();
        let plain = compile_hlsl(FLOAT, "main", "cs_6_0", ShaderBinaryType::Spirv).unwrap();
        check_16bit(&plain, &without, "test").unwrap();
    }
}
