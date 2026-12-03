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
//! Without a SPIR-V target, ray queries get Vulkan 1.2, found by also scanning the includes DXC
//! loaded (possibly compiling twice); an explicit `spirv_env` skips the scan and the second compile.

#[cfg(feature = "dxc")]
pub mod dxc;
#[cfg(feature = "naga")]
pub mod naga_compile;
mod reflect;
mod diagnostics;
pub use diagnostics::{Diagnostic, Severity};
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub(crate) use diagnostics::msl_error;
#[cfg(any(feature = "naga", feature = "spirv-cross"))]
pub(crate) use diagnostics::shader_error;
#[cfg(feature = "naga")]
pub(crate) use diagnostics::naga_diagnostic;
mod options;
pub use options::{CompileOptions, IncludeDir, IncludeMap, IncludeResolver, Optimization, SpirvEnv};
pub use reflect::{MslKind, MslSlot, Reflection, ResolvedBindings, ShaderBinding, reflect_spirv, reflect_spirv_used};
pub(crate) use reflect::{unbound_error, unbound_item};
#[cfg(feature = "dxc")]
pub(crate) use reflect::class_letter;
#[cfg(feature = "dxc")]
pub(crate) use reflect::spirv_push_constant;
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
    /// Every resource declared, used or not (names given for unused ones are ignored).
    declared: Arc<Mutex<Option<Arc<Reflection>>>>,
    /// The resources the SPIR-V its MSL was made from declares: what the MSL numbers.
    msl_numbered: Arc<Mutex<Option<Arc<Vec<MslSlot>>>>>,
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
        Self { source: Arc::new(source), cache: Arc::default(), reflection: Arc::default(), declared: Arc::default(), msl_numbered: Arc::default(), compiles: Arc::default() }
    }

    /// How many times this shader was compiled (once per binary type it was needed for).
    #[doc(hidden)]
    pub fn compile_count(&self) -> usize {
        self.compiles.load(Ordering::Relaxed)
    }

    /// Used view: the resources the shader's entry point uses, by name (computed once), what a
    /// pipeline must be given. HLSL is reflected from its SPIR-V compilation, WGSL/GLSL from
    /// naga, a precompiled SPIR-V blob with [`ShaderBlob::reflect_used`]. Note that
    /// [`ShaderBlob::reflect`] gives the declared view: for a blob,
    /// `Shader::from(blob.clone()).reflect()` is `blob.reflect_used()`, not `blob.reflect()`.
    /// [`reflect_declared`](Self::reflect_declared) gives the declared view of a `Shader`.
    pub fn reflect(&self) -> Result<Arc<Reflection>> {
        if let Some(r) = self.reflection.lock().unwrap().clone() {
            return Ok(r);
        }
        let r = Arc::new(match &*self.source {
            Source::Hlsl { .. } => reflect_spirv_used(&self.compile(ShaderBinaryType::Spirv)?.code)?,
            Source::Wgsl { source, entry_point } => reflect_wgsl_used(source, entry_point)?,
            Source::Glsl { source, entry_point } => reflect_glsl_used(source, entry_point)?,
            Source::Blob(b) => b.reflect_used()?,
        });
        *self.reflection.lock().unwrap() = Some(r.clone());
        Ok(r)
    }

    /// For MSL, what the SPIR-V it is made from declares (see `ShaderSource::msl_numbered`).
    fn keep_msl_numbered(&self, target: ShaderBinaryType, spirv: Option<&[u8]>) {
        if let (ShaderBinaryType::Msl, Some(Ok(r))) = (target, spirv.map(reflect::spirv_msl_slots)) {
            *self.msl_numbered.lock().unwrap() = Some(Arc::new(r));
        }
    }

    /// Declared view: every resource the shader declares, used by its entry point or not
    /// (computed once). A pipeline given a name from it that the entry point does not use
    /// accepts and ignores it.
    pub fn reflect_declared(&self) -> Result<Arc<Reflection>> {
        if let Some(r) = self.declared.lock().unwrap().clone() {
            return Ok(r);
        }
        let r = Arc::new(match &*self.source {
            Source::Hlsl { .. } => reflect_spirv(&self.compile(ShaderBinaryType::Spirv)?.code)?,
            Source::Wgsl { source, .. } => reflect_wgsl(source)?,
            Source::Glsl { source, .. } => reflect_glsl(source)?,
            Source::Blob(b) => b.reflect()?,
        });
        *self.declared.lock().unwrap() = Some(r.clone());
        Ok(r)
    }

    /// The compiled blob for `target`, compiling it on first use.
    pub fn compile(&self, target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        if let Some(blob) = self.cache.lock().unwrap().get(&target) {
            return Ok(blob.clone());
        }
        let blob = Arc::new(match &*self.source {
            Source::Hlsl { source, entry_point, profile, options } => {
                let (blob, spirv) = compile_hlsl_reflecting(source, entry_point, profile, options, target)?;
                // The SPIR-V the MSL is made from differs from the `Spirv` target only in image
                // formats and debug info flags: the same bindings, so either reflection serves.
                if let Some(Ok(r)) = spirv.as_deref().map(reflect_spirv_used) {
                    self.reflection.lock().unwrap().get_or_insert_with(|| Arc::new(r));
                }
                self.keep_msl_numbered(target, spirv.as_deref());
                blob
            }
            Source::Wgsl { source, entry_point } | Source::Glsl { source, entry_point } => {
                let (blob, spirv) = compile_naga(source, entry_point, target, matches!(*self.source, Source::Glsl { .. }))?;
                self.keep_msl_numbered(target, spirv.as_deref());
                blob
            }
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
    /// The resources the entry point uses, by name: what a pipeline must be given.
    fn reflection(&self) -> Result<Arc<Reflection>>;
    /// Every resource declared, used or not: a name given for one the entry point does not use
    /// is accepted and ignored.
    #[doc(hidden)]
    fn declared_reflection(&self) -> Result<Arc<Reflection>> {
        self.reflection()
    }
    /// The DXIL has each resource at the register of its slot (WGSL/GLSL through naga): D3D12
    /// may leave holes in its tables.
    #[doc(hidden)]
    fn registers_are_slots(&self) -> bool {
        false
    }
    /// Metal compute: the resources the compiled MSL numbers its buffers, textures and samplers
    /// over (every one the SPIR-V it was made from declares), once compiled; `None` when not
    /// known (MSL blobs).
    #[doc(hidden)]
    fn msl_numbered(&self) -> Option<Arc<Vec<MslSlot>>> {
        None
    }
    /// The SPIR-V of an HLSL source, `None` for anything else: D3D12 pipelines map its slots to
    /// the registers of the DXIL.
    #[doc(hidden)]
    fn hlsl_spirv(&self) -> Option<Result<Arc<ShaderBlob>>> {
        None
    }
}

impl ShaderSource for Shader {
    fn blob_for(&self, target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        self.compile(target)
    }
    fn reflection(&self) -> Result<Arc<Reflection>> {
        self.reflect()
    }
    fn hlsl_spirv(&self) -> Option<Result<Arc<ShaderBlob>>> {
        matches!(*self.source, Source::Hlsl { .. }).then(|| self.compile(ShaderBinaryType::Spirv))
    }
    fn declared_reflection(&self) -> Result<Arc<Reflection>> {
        self.reflect_declared()
    }
    fn registers_are_slots(&self) -> bool {
        matches!(*self.source, Source::Wgsl { .. } | Source::Glsl { .. })
    }
    fn msl_numbered(&self) -> Option<Arc<Vec<MslSlot>>> {
        self.msl_numbered.lock().unwrap().clone()
    }
}

impl ShaderSource for ShaderBlob {
    fn blob_for(&self, _target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        // A backend that cannot take this format reports it at pipeline creation.
        Ok(Arc::new(self.clone()))
    }
    fn reflection(&self) -> Result<Arc<Reflection>> {
        self.reflect_used().map(Arc::new)
    }
    fn declared_reflection(&self) -> Result<Arc<Reflection>> {
        self.reflect().map(Arc::new)
    }
}

impl ShaderBlob {
    /// Declared view: the resources by name of a SPIR-V blob, used or only declared (other
    /// formats carry no names: use a [`Shader`]). See [`reflect_used`](Self::reflect_used).
    pub fn reflect(&self) -> Result<Reflection> {
        match self.binary_type {
            ShaderBinaryType::Spirv => reflect_spirv(&self.code),
            other => Err(Error::Unsupported(format!(
                "resource names of a precompiled {other:?} blob: compile from source (compushady::shaders) or use SPIR-V"
            ))),
        }
    }

    /// Used view: as [`reflect`](Self::reflect), only the resources the functions use (what a
    /// pipeline must be given).
    pub fn reflect_used(&self) -> Result<Reflection> {
        match self.binary_type {
            ShaderBinaryType::Spirv => reflect_spirv_used(&self.code),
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
            ShaderBinaryType::Spirv => spirv_capabilities(spirv_words(&self.code)).any(|c| SPIRV_16BIT_CAPABILITIES.contains(&c)),
            ShaderBinaryType::Dxil => dxil_uses_16bit(&self.code),
            _ => false,
        }
    }
}

/// Spec §3.4: a blob needing 16-bit types on a device without them is `Error::Unsupported`.
pub(crate) fn check_16bit(blob: &ShaderBlob, capabilities: &crate::Capabilities, device: &str) -> Result<()> {
    if blob.uses_16bit_types() && !capabilities.shader_16bit {
        return Err(Error::Unsupported(format!("16-bit shader types (enable_16bit_types) need Capabilities::shader_16bit, which {device} lacks")));
    }
    Ok(())
}

/// SPIR-V capabilities StoragePushConstant16 and StorageInputOutput16.
const STORAGE_PUSH_CONSTANT16: u32 = 4435;
const STORAGE_INPUT_OUTPUT16: u32 = 4436;

/// OpCapability Float16, Int16, StorageBuffer16BitAccess, UniformAndStorageBuffer16BitAccess,
/// StoragePushConstant16 or StorageInputOutput16.
const SPIRV_16BIT_CAPABILITIES: [u32; 6] = [9, 22, 4433, 4434, STORAGE_PUSH_CONSTANT16, STORAGE_INPUT_OUTPUT16];

/// The little-endian words of a SPIR-V blob, without copying it.
fn spirv_words(code: &[u8]) -> impl Iterator<Item = u32> + '_ {
    code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()))
}

/// The capabilities a SPIR-V module declares. The logical layout puts every OpCapability right
/// after the 5-word header, before OpExtension, OpExtInstImport and OpMemoryModel, so the scan
/// stops at the first other instruction (or a malformed one) without reading the rest.
fn spirv_capabilities(words: impl IntoIterator<Item = u32>) -> impl Iterator<Item = u32> {
    const OP_CAPABILITY: u32 = 17;
    let mut words = words.into_iter().skip(5);
    std::iter::from_fn(move || {
        let head = words.next()?;
        let count = (head >> 16) as usize;
        if head & 0xffff != OP_CAPABILITY || count < 2 {
            return None;
        }
        let capability = words.next()?;
        if count > 2 {
            words.nth(count - 3)?;
        }
        Some(capability)
    })
}

/// Vulkan: SPIR-V declaring 16-bit push constants or stage inputs/outputs needs the
/// storagePushConstant16 or storageInputOutput16 feature, which `shader_16bit` does not imply.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn check_spirv_16bit_features(words: impl IntoIterator<Item = u32>, push_constant16: bool, input_output16: bool, device: &str) -> Result<()> {
    for capability in spirv_capabilities(words) {
        if capability == STORAGE_PUSH_CONSTANT16 && !push_constant16 {
            return Err(Error::Unsupported(format!("16-bit push constants (StoragePushConstant16) need the storagePushConstant16 feature, which {device} lacks")));
        }
        if capability == STORAGE_INPUT_OUTPUT16 && !input_output16 {
            return Err(Error::Unsupported(format!("16-bit stage inputs/outputs (StorageInputOutput16) need the storageInputOutput16 feature, which {device} lacks")));
        }
    }
    Ok(())
}

/// The DXIL container's SFI0 part has D3D_SHADER_REQUIRES_NATIVE_16BIT_OPS (0x40000).
fn dxil_uses_16bit(code: &[u8]) -> bool {
    const NATIVE_16BIT_OPS: u64 = 0x40000;
    let u32_at = |o: usize| code.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    if code.get(0..4) != Some(b"DXBC") {
        return false;
    }
    let Some(parts) = u32_at(28) else { return false };
    // A corrupt count cannot make the scan outlast the offsets the blob can hold.
    let parts = parts.min(code.len().saturating_sub(32) / 4);
    (0..parts).filter_map(|p| u32_at(32 + p * 4)).any(|o| {
        code.get(o..o + 4) == Some(b"SFI0") && code.get(o + 8..o + 16).is_some_and(|f| u64::from_le_bytes(f.try_into().unwrap()) & NATIVE_16BIT_OPS != 0)
    })
}

/// Declared view: the resources of HLSL source by name (compiled to SPIR-V to read them).
/// An optimizing compile drops unused resources; with `Optimization::O0` this lists them too
/// ([`reflect_hlsl_used`] does not).
pub fn reflect_hlsl(source: &str, entry_point: &str, profile: &str) -> Result<Reflection> {
    reflect_hlsl_with(source, entry_point, profile, &CompileOptions::default())
}

/// Declared view: [`reflect_hlsl`] with `options` (names behind an `#ifdef` reflect as compiled).
pub fn reflect_hlsl_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection> {
    reflect_spirv(&compile_hlsl_with(source, entry_point, profile, options, ShaderBinaryType::Spirv)?.code)
}

/// Used view: [`reflect_hlsl`], only the resources the shader uses (what [`hlsl`] shaders
/// reflect).
pub fn reflect_hlsl_used(source: &str, entry_point: &str, profile: &str) -> Result<Reflection> {
    reflect_hlsl_used_with(source, entry_point, profile, &CompileOptions::default())
}

/// Used view: [`reflect_hlsl_with`], only the resources the shader uses (an unoptimized
/// compile also declares unused ones).
pub fn reflect_hlsl_used_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection> {
    reflect_spirv_used(&compile_hlsl_with(source, entry_point, profile, options, ShaderBinaryType::Spirv)?.code)
}

/// Used view: the resources `entry_point` of WGSL source uses (what [`wgsl`] shaders reflect).
pub fn reflect_wgsl_used(source: &str, entry_point: &str) -> Result<Reflection> {
    reflect_entry(source, entry_point, false)
}

/// Used view: the resources `entry_point` of GLSL source uses (what [`glsl`] shaders reflect).
pub fn reflect_glsl_used(source: &str, entry_point: &str) -> Result<Reflection> {
    reflect_entry(source, entry_point, true)
}

/// The resources `entry_point` of WGSL (or, `glsl`, GLSL) source uses.
fn reflect_entry(source: &str, entry_point: &str, glsl: bool) -> Result<Reflection> {
    #[cfg(feature = "naga")]
    {
        let mut module = if glsl { naga_compile::parse_glsl(source)? } else { naga_compile::parse_wgsl(source)? };
        naga_compile::remap_to_compushady(&mut module);
        Ok(naga_compile::reflect_entry(&module, entry_point))
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = (source, entry_point);
        Err(Error::Unsupported(format!("{} reflection (naga feature)", if glsl { "GLSL" } else { "WGSL" })))
    }
}

/// Declared view: the resources of WGSL source by name, every one the module declares, for
/// all its entry points (see [`reflect_wgsl_used`]).
pub fn reflect_wgsl(source: &str) -> Result<Reflection> {
    #[cfg(feature = "naga")]
    {
        let mut module = naga_compile::parse_wgsl(source)?;
        naga_compile::remap_to_compushady(&mut module);
        Ok(reflect::reflect_naga(&module, None))
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = source;
        Err(Error::Unsupported("WGSL reflection (naga feature)".into()))
    }
}

/// Declared view: the resources of GLSL source by name, every one the module declares (see
/// [`reflect_glsl_used`]).
pub fn reflect_glsl(source: &str) -> Result<Reflection> {
    #[cfg(feature = "naga")]
    {
        let mut module = naga_compile::parse_glsl(source)?;
        naga_compile::remap_to_compushady(&mut module);
        Ok(reflect::reflect_naga(&module, None))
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
    compile_hlsl_reflecting(source, entry_point, profile, options, binary_type).map(|(blob, _)| blob)
}

/// As [`compile_hlsl_with`], with the SPIR-V MSL and GLSL are made from (so that a [`Shader`]
/// reflects without compiling SPIR-V again, and knows what its MSL numbers).
fn compile_hlsl_reflecting(source: &str, entry_point: &str, profile: &str, options: &CompileOptions, binary_type: ShaderBinaryType) -> Result<(ShaderBlob, Option<Vec<u8>>)> {
    #[cfg(feature = "dxc")]
    {
        let output = match binary_type {
            ShaderBinaryType::Dxil => dxc::DxcOutput::Dxil,
            ShaderBinaryType::Spirv => dxc::DxcOutput::Spirv,
            // MSL and GLSL: through SPIR-V and SPIRV-Cross (as the legacy module did).
            // Ray tracing libraries on Metal: kept as HLSL, the RayTracer rewrites them.
            #[cfg(feature = "spirv-cross")]
            ShaderBinaryType::Msl if profile.starts_with("lib_") => return Ok((rt_emulation::library_blob(source, profile, options)?, None)),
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
                return Ok((from_spirv(spirv.clone(), binary_type, "HLSL")?, Some(spirv)));
            }
            other => return Err(unsupported("HLSL", other)),
        };
        let code = dxc::compile_with_options(source, entry_point, profile, output, &[], options)?;
        let entry_point = (!profile.starts_with("lib_")).then(|| entry_point.to_string());
        Ok((ShaderBlob { binary_type, code, entry_point, workgroup_size: [0; 3] }, None))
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
        from_module(naga_compile::parse_wgsl(source)?, entry_point, binary_type, "WGSL").map(|(b, _)| b)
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
        from_module(naga_compile::parse_glsl(source)?, entry_point, binary_type, "GLSL").map(|(b, _)| b)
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

/// The blob, with the SPIR-V MSL and GLSL are made from.
#[cfg(feature = "naga")]
fn from_module(mut module: naga::Module, entry_point: &str, binary_type: ShaderBinaryType, lang: &str) -> Result<(ShaderBlob, Option<Vec<u8>>)> {
    naga_compile::remap_to_compushady(&mut module);
    match binary_type {
        ShaderBinaryType::Spirv => {
            let (code, entry, workgroup_size) = naga_compile::to_spirv(&module, entry_point)?;
            Ok((ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size }, None))
        }
        #[cfg(feature = "dxc")]
        ShaderBinaryType::Dxil => {
            let (hlsl, entry, workgroup_size) = naga_compile::to_hlsl(&module, entry_point)?;
            let profile = naga_compile::hlsl_profile(&module, entry_point)?;
            let code = dxc::compile(&hlsl, &entry, profile, dxc::DxcOutput::Dxil, &[])?;
            Ok((ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size }, None))
        }
        #[cfg(feature = "spirv-cross")]
        ShaderBinaryType::Msl | ShaderBinaryType::Glsl => {
            let (spirv, _, _) = naga_compile::to_spirv(&module, entry_point)?;
            Ok((from_spirv(spirv.clone(), binary_type, lang)?, Some(spirv)))
        }
        other => Err(unsupported(lang, other)),
    }
}

/// WGSL (or, `glsl`, GLSL) compiled for `binary_type`, with the SPIR-V MSL and GLSL are made
/// from.
fn compile_naga(source: &str, entry_point: &str, binary_type: ShaderBinaryType, glsl: bool) -> Result<(ShaderBlob, Option<Vec<u8>>)> {
    #[cfg(feature = "naga")]
    {
        let module = if glsl { naga_compile::parse_glsl(source)? } else { naga_compile::parse_wgsl(source)? };
        from_module(module, entry_point, binary_type, if glsl { "GLSL" } else { "WGSL" })
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = (source, entry_point);
        Err(unsupported(if glsl { "GLSL" } else { "WGSL" }, binary_type))
    }
}

// The SPIR-V and DXIL scanners need no DXC; the tests compiling HLSL do.
#[cfg(test)]
mod tests {
    use super::*;

    /// A module header, then `body` (one word per entry, instruction heads included).
    fn module(body: &[u32]) -> Vec<u32> {
        [0x0723_0203, 0x0001_0000, 0, 100, 0].iter().chain(body).copied().collect()
    }
    fn capability(c: u32) -> [u32; 2] {
        [(2 << 16) | 17, c]
    }

    #[test]
    fn spirv_capabilities_stop_after_the_declarations() {
        // OpCapability Shader, OpCapability StorageInputOutput16, OpExtension "SPV_KHR_16bit_storage"
        // (4 words), then a stray OpCapability Float16 that the logical layout does not allow there.
        let mut body = Vec::new();
        body.extend(capability(1));
        body.extend(capability(STORAGE_INPUT_OUTPUT16));
        body.extend([(4 << 16) | 10, 0, 0, 0]);
        body.extend(capability(9));
        assert_eq!(spirv_capabilities(module(&body)).collect::<Vec<_>>(), [1, STORAGE_INPUT_OUTPUT16]);
        // Truncated or malformed input ends the scan instead of failing.
        assert_eq!(spirv_capabilities([0x0723_0203, 1]).count(), 0);
        assert_eq!(spirv_capabilities(module(&[17])).count(), 0);
        assert_eq!(spirv_capabilities(module(&[(3 << 16) | 17, 9])).count(), 0);
        // The 16-bit stage IO capability needs its feature; the push constant one is absent.
        let words = module(&body);
        assert!(matches!(check_spirv_16bit_features(words.iter().copied(), false, false, "test"), Err(Error::Unsupported(m)) if m.contains("storageInputOutput16")));
        check_spirv_16bit_features(words.iter().copied(), false, true, "test").unwrap();
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn sixteen_bit_push_constants_need_the_feature() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let blob = compile_hlsl_with(PUSH_HALF, "main", "cs_6_2", &CompileOptions::default().enable_16bit_types(), ShaderBinaryType::Spirv).unwrap();
        assert!(blob.uses_16bit_types());
        assert!(spirv_capabilities(spirv_words(&blob.code)).any(|c| c == STORAGE_PUSH_CONSTANT16));
        let words = || spirv_words(&blob.code);
        assert!(matches!(check_spirv_16bit_features(words(), false, true, "test"), Err(Error::Unsupported(m)) if m.contains("storagePushConstant16")));
        check_spirv_16bit_features(words(), true, false, "test").unwrap();
        // Shaders without 16-bit push constants or stage IO pass with neither feature.
        let half = compile_hlsl_with(HALF, "main", "cs_6_2", &CompileOptions::default().enable_16bit_types(), ShaderBinaryType::Spirv).unwrap();
        check_spirv_16bit_features(spirv_words(&half.code), false, false, "test").unwrap();
    }

    #[test]
    fn dxil_part_count_is_clamped() {
        // A DXBC header claiming 2^32 - 1 parts and holding none returns at once.
        let mut code = b"DXBC".to_vec();
        code.resize(28, 0);
        code.extend(u32::MAX.to_le_bytes());
        assert!(!dxil_uses_16bit(&code));
    }

    #[cfg(feature = "dxc")]
    const HALF: &str = "struct Half2 { float16_t2 v; };
RWStructuredBuffer<Half2> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0].v = float16_t2(0.5, 1.5); }
";
    #[cfg(feature = "dxc")]
    const FLOAT: &str = "RWStructuredBuffer<float> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = 0.5; }
";
    #[cfg(feature = "dxc")]
    const PUSH_HALF: &str = "struct Push { float16_t2 v; };\n[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);\nRWStructuredBuffer<uint> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0] = uint(asuint16(push.v.x)) | (uint(asuint16(push.v.y)) << 16); }\n";

    #[cfg(feature = "dxc")]
    #[test]
    fn sixteen_bit_blobs_are_detected() {
        if !dxc::available() {
            println!("skipped: no dxc");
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

    #[cfg(feature = "dxc")]
    #[test]
    fn sixteen_bit_blobs_need_the_capability() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let blob = compile_hlsl_with(HALF, "main", "cs_6_2", &CompileOptions::default().enable_16bit_types(), ShaderBinaryType::Spirv).unwrap();
        let without = crate::Capabilities::default();
        let with = crate::Capabilities { shader_16bit: true, ..Default::default() };
        assert!(matches!(check_16bit(&blob, &without, "test"), Err(Error::Unsupported(m)) if m.contains("16-bit") && m.contains("Capabilities::shader_16bit")));
        check_16bit(&blob, &with, "test").unwrap();
        let plain = compile_hlsl(FLOAT, "main", "cs_6_0", ShaderBinaryType::Spirv).unwrap();
        check_16bit(&plain, &without, "test").unwrap();
    }
}
