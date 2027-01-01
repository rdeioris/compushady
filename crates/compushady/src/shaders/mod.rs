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

pub mod cache;
#[cfg(feature = "dxc")]
pub mod dxc;
#[cfg(feature = "naga")]
pub mod naga_compile;
#[cfg(feature = "naga")]
pub(crate) mod immediates;
mod reflect;
mod info;
pub use info::{MemberLayout, PushConstantMember, PushConstants, ScalarKind, ShaderReflection, ShaderResource, ShaderStage};
#[cfg(feature = "dxc")]
pub(crate) use info::unbound_registers;
mod diagnostics;
pub use diagnostics::{Diagnostic, Severity};
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub(crate) use diagnostics::msl_error;
#[cfg(any(feature = "naga", feature = "spirv-cross"))]
pub(crate) use diagnostics::shader_error;
#[cfg(feature = "naga")]
pub(crate) use diagnostics::naga_diagnostic;
mod options;
pub use options::{CompileOptions, IncludeDir, IncludeMap, IncludeResolver, Optimization, SpirvEnv, WgslOptions};
pub use reflect::{MslKind, MslSlot, Reflection, ResolvedBindings, ShaderBinding, reflect_spirv, reflect_spirv_used};
pub(crate) use reflect::{unbound_error, unbound_item};
#[cfg(feature = "dxc")]
pub(crate) use reflect::class_letter;
#[cfg(feature = "dxc")]
pub(crate) use reflect::spirv_push_constant;
#[cfg(feature = "spirv-cross")]
pub(crate) mod msl_int64;
#[cfg(feature = "spirv-cross")]
pub(crate) mod msl_private_reads;
#[cfg(feature = "spirv-cross")]
pub(crate) mod msl_user_ids;
#[cfg(feature = "spirv-cross")]
pub(crate) mod msl_view_index;
#[cfg(feature = "spirv-cross")]
pub mod spirv_cross_compile;
/// Shader Execution Reordering's hint (`dx::MaybeReorderThread`) on every backend.
pub(crate) mod reorder;
/// Any hit shaders that store only what they changed in the payload (an NVIDIA driver fault).
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub(crate) mod payload;
/// Shader Execution Reordering's hit objects (`dx::HitObject`) on every backend.
pub(crate) mod hit_object;
#[cfg(all(feature = "dxc", feature = "spirv-cross"))]
pub(crate) mod rt_emulation;

/// The SPIR-V binding of the Metal ray tracing emulation's dispatch constants (`b1023`, CBVs at
/// bindings 0..1024): outside `rt_emulation`, which needs DXC, so SPIRV-Cross builds without it
/// (iOS: naga + SPIRV-Cross) still keep that slot apart.
#[cfg(feature = "spirv-cross")]
pub(crate) const RT_DISPATCH_BINDING: u32 = 1023;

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
    Wgsl { source: String, entry_point: String, options: WgslOptions },
    Glsl { source: String, entry_point: String },
    /// WGSL handed to the browser as it is, its bindings declared by the application.
    LaidOut(LaidOutWgsl),
    /// Already compiled (or MSL source): used as is, for its own binary format only.
    Blob(ShaderBlob),
}

/// What a binding of a [`WgslLayout`] is, in WebGPU's words (`GPUBindGroupLayoutEntry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WgslBindingType {
    /// `dynamic`: the size of the window a dynamic offset moves.
    Uniform { dynamic: Option<u32> },
    Storage { read_only: bool },
    /// "filtering", "non-filtering" or "comparison".
    Sampler(&'static str),
    Texture { sample_type: &'static str, dimension: &'static str, multisampled: bool },
    StorageTexture { access: &'static str, format: &'static str, dimension: &'static str },
}

impl WgslBindingType {
    pub fn class(&self) -> crate::BindingClass {
        use crate::BindingClass as C;
        match self {
            Self::Uniform { .. } => C::Cbv,
            Self::Storage { read_only: true } | Self::Texture { .. } => C::Srv,
            Self::Storage { read_only: false } | Self::StorageTexture { .. } => C::Uav,
            Self::Sampler(_) => C::Sampler,
        }
    }
}

/// One resource of a [`WgslLayout`]: `@group(group) @binding(binding)`, seen by the stages of
/// `visibility` (`GPUShaderStage`: 1 vertex, 2 fragment, 4 compute).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WgslBinding {
    pub group: u32,
    pub binding: u32,
    pub visibility: u32,
    pub ty: WgslBindingType,
}

/// The bind group layouts of a WGSL pipeline, as the application declares them: every resource
/// is named `g<group>b<binding>` ([`WgslLayout::name`]), its slot counted per class in the
/// (group, binding) order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslLayout {
    bindings: Vec<WgslBinding>,
    reflection: Arc<Reflection>,
}

impl WgslLayout {
    pub fn new(mut bindings: Vec<WgslBinding>) -> Self {
        bindings.sort_by_key(|b| (b.group, b.binding));
        let mut next = [0u32; 4];
        let named = bindings.iter().map(|b| {
            let class = b.ty.class();
            let n = &mut next[class as usize & 3];
            *n += 1;
            ShaderBinding { name: Self::name(b.group, b.binding), class, slot: *n - 1 }
        });
        let reflection = Arc::new(Reflection { bindings: named.collect() });
        Self { bindings, reflection }
    }
    /// The name a resource is given to a pipeline by.
    pub fn name(group: u32, binding: u32) -> String {
        format!("g{group}b{binding}")
    }
    /// The bindings, by (group, binding), each with its class's slot.
    pub(crate) fn slots(&self) -> impl Iterator<Item = (&WgslBinding, u32)> {
        self.bindings.iter().zip(self.reflection.bindings.iter().map(|b| b.slot))
    }
}

/// See [`wgsl_laid_out`].
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct LaidOutWgsl {
    pub(crate) source: Arc<str>,
    pub(crate) entry_point: String,
    pub(crate) layout: Arc<WgslLayout>,
}

/// WGSL for the browser's WebGPU as it is written, with the bind group layout the application
/// knows it to have: nothing parses, checks or rewrites it here (the browser reports what is
/// wrong with it), so a pipeline costs what the browser takes. Both stages of a pipeline must
/// be given this way, with one `layout`. WebGL2 takes it too: naga reads a source once for all
/// its entry points and writes each stage's GLSL. `Error::Unsupported` on every other backend.
pub fn wgsl_laid_out(source: Arc<str>, entry_point: &str, layout: Arc<WgslLayout>) -> Shader {
    Shader::new(Source::LaidOut(LaidOutWgsl { source, entry_point: entry_point.into(), layout }))
}

/// A shader as written: compiled for each device's binary format when first needed.
#[derive(Clone)]
pub struct Shader {
    source: Arc<Source>,
    cache: Arc<Mutex<HashMap<ShaderBinaryType, Arc<ShaderBlob>>>>,
    /// The library's DXIL as lib_6_9, for D3D12 devices that reorder (made once).
    reorder: Arc<std::sync::OnceLock<Option<Result<Arc<ShaderBlob>>>>>,
    reflection: Arc<Mutex<Option<Arc<Reflection>>>>,
    /// Every resource declared, used or not (names given for unused ones are ignored).
    declared: Arc<Mutex<Option<Arc<Reflection>>>>,
    /// What the shader declares (`shader_reflection`).
    info: Arc<Mutex<Option<Arc<ShaderReflection>>>>,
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
            Source::LaidOut(w) => format!("laid out WGSL {}", w.entry_point),
            Source::Blob(b) => format!("{:?} blob", b.binary_type),
        };
        f.debug_struct("Shader").field("source", &kind).finish()
    }
}

impl Shader {
    fn new(source: Source) -> Self {
        Self { source: Arc::new(source), cache: Arc::default(), reorder: Arc::default(), reflection: Arc::default(), declared: Arc::default(), info: Arc::default(), msl_numbered: Arc::default(), compiles: Arc::default() }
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
            Source::Hlsl { source, entry_point, profile, options } => match self.compile(ShaderBinaryType::Spirv) {
                // Names still reflect from DXC's SPIR-V, which never runs (the shader may be for D3D12).
                Err(Error::Unsupported(m)) if m.starts_with(BYTE_ADDRESS_REFUSAL) => reflect_hlsl_unchecked(source, entry_point, profile, options, true)?,
                blob => reflect_spirv_used(&blob?.code)?,
            },
            Source::Wgsl { source, entry_point, .. } => reflect_wgsl_used(source, entry_point)?,
            Source::Glsl { source, entry_point } => reflect_glsl_used(source, entry_point)?,
            Source::LaidOut(w) => return Ok(w.layout.reflection.clone()),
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
            Source::Hlsl { source, entry_point, profile, options } => match self.compile(ShaderBinaryType::Spirv) {
                Err(Error::Unsupported(m)) if m.starts_with(BYTE_ADDRESS_REFUSAL) => reflect_hlsl_unchecked(source, entry_point, profile, options, false)?,
                blob => reflect_spirv(&blob?.code)?,
            },
            Source::Wgsl { source, .. } => reflect_wgsl(source)?,
            Source::Glsl { source, .. } => reflect_glsl(source)?,
            Source::LaidOut(w) => return Ok(w.layout.reflection.clone()),
            Source::Blob(b) => b.reflect()?,
        });
        *self.declared.lock().unwrap() = Some(r.clone());
        Ok(r)
    }

    /// What the shader declares (computed once): stage, entry point, thread-group size, the
    /// resources its entry point reads at compushady's slots, and its push constants with
    /// their members. The same on every backend: HLSL is reflected from its SPIR-V compile
    /// (from its DXIL, without push constants, when it only compiles to DXIL), WGSL and GLSL
    /// from naga, a precompiled blob with [`ShaderBlob::shader_reflection`].
    pub fn shader_reflection(&self) -> Result<Arc<ShaderReflection>> {
        if let Some(r) = self.info.lock().unwrap().clone() {
            return Ok(r);
        }
        let r = Arc::new(match &*self.source {
            Source::Hlsl { source, entry_point, profile, options } => {
                let entry = (!profile.starts_with("lib_")).then_some(entry_point.as_str());
                match self.compile(ShaderBinaryType::Spirv) {
                    Ok(blob) => info::reflect_spirv_info(&blob.code, entry)?,
                    // The SPIR-V is refused for what it would run, not for what it declares.
                    #[cfg(feature = "dxc")]
                    Err(Error::Unsupported(m)) if m.starts_with(BYTE_ADDRESS_REFUSAL) => {
                        info::reflect_spirv_info(&dxc::compile_with_options(source, entry_point, profile, dxc::DxcOutput::Spirv, &[], options)?, entry)?
                    }
                    Err(e) => {
                        let _ = (source, options);
                        self.compile(ShaderBinaryType::Dxil).and_then(|blob| blob.shader_reflection()).map_err(|_| e)?
                    }
                }
            }
            Source::LaidOut(_) => return Err(Error::Unsupported("what laid out WGSL declares: only its layout is known".into())),
            Source::Wgsl { source, entry_point, .. } => reflect_naga_source(source, entry_point, false)?,
            Source::Glsl { source, entry_point } => reflect_naga_source(source, entry_point, true)?,
            Source::Blob(b) => b.shader_reflection()?,
        });
        *self.info.lock().unwrap() = Some(r.clone());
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
            Source::Wgsl { source, entry_point, options } => {
                let (blob, spirv) = compile_naga(source, entry_point, target, false, *options)?;
                self.keep_msl_numbered(target, spirv.as_deref());
                blob
            }
            Source::Glsl { source, entry_point } => {
                let (blob, spirv) = compile_naga(source, entry_point, target, true, WgslOptions::default())?;
                self.keep_msl_numbered(target, spirv.as_deref());
                blob
            }
            Source::LaidOut(_) => return Err(unsupported("WGSL with its own layout", target)),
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
    /// Every slot the shader declares, named or not: what checks of slots (not of names) read.
    #[doc(hidden)]
    fn declared_slots(&self) -> Result<Arc<Reflection>> {
        self.declared_reflection()
    }
    /// The slots the entry point uses, named or not (naga's SPIR-V has no names): what a
    /// pipeline binding by slot is checked against.
    #[doc(hidden)]
    fn used_slots(&self) -> Result<Arc<Reflection>> {
        self.reflection()
    }
    /// The WGSL and its layout, of a [`wgsl_laid_out`] shader.
    #[doc(hidden)]
    fn laid_out(&self) -> Option<&LaidOutWgsl> {
        None
    }
    /// The DXIL has each resource at the register of its slot (WGSL/GLSL through naga): D3D12
    /// may leave holes in its tables.
    #[doc(hidden)]
    fn registers_are_slots(&self) -> bool {
        false
    }
    /// The register (`b#`) the DXIL reads its push constants at, when the source says (WGSL and
    /// GLSL through naga: after every uniform of the module, not only those the pipeline binds).
    #[doc(hidden)]
    fn push_register(&self) -> Option<u32> {
        None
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
    /// An HLSL ray tracing library whose source calls `dx::MaybeReorderThread` or uses
    /// `dx::HitObject` with a target below lib_6_9: its DXIL compiled as lib_6_9, where they
    /// reach the driver (D3D12 devices with `shader_execution_reordering`, `hit_objects`).
    #[doc(hidden)]
    fn reorder_dxil(&self) -> Option<Result<Arc<ShaderBlob>>> {
        None
    }
    /// An HLSL source that uses `dx::HitObject`.
    #[doc(hidden)]
    fn uses_hit_objects(&self) -> bool {
        false
    }
}

impl ShaderSource for Shader {
    fn blob_for(&self, target: ShaderBinaryType) -> Result<Arc<ShaderBlob>> {
        self.compile(target)
    }
    fn uses_hit_objects(&self) -> bool {
        matches!(&*self.source, Source::Hlsl { source, .. } if hit_object::uses_hit_objects(source))
    }
    fn reorder_dxil(&self) -> Option<Result<Arc<ShaderBlob>>> {
        self.reorder
            .get_or_init(|| {
                let Source::Hlsl { source, entry_point, profile, options } = &*self.source else {
                    return None;
                };
                let raised = reorder::raised_profile(profile, source)?;
                #[cfg(feature = "dxc")]
                {
                    // Below Shader Model 6.7 payloads need no access qualifiers, and the source
                    // was written for that: DXC is told to keep to it.
                    self.compiles.fetch_add(1, Ordering::Relaxed);
                    Some(dxc::compile_with_options(source, entry_point, &raised, dxc::DxcOutput::Dxil, &["-disable-payload-qualifiers"], options).map(|code| {
                        Arc::new(ShaderBlob { binary_type: ShaderBinaryType::Dxil, code, entry_point: None, workgroup_size: [0; 3] })
                    }))
                }
                #[cfg(not(feature = "dxc"))]
                {
                    let _ = (raised, entry_point, options);
                    None
                }
            })
            .clone()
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
    fn laid_out(&self) -> Option<&LaidOutWgsl> {
        match &*self.source {
            Source::LaidOut(w) => Some(w),
            _ => None,
        }
    }
    fn registers_are_slots(&self) -> bool {
        matches!(*self.source, Source::Wgsl { .. } | Source::Glsl { .. })
    }
    fn push_register(&self) -> Option<u32> {
        #[cfg(feature = "naga")]
        {
            let module = match &*self.source {
                Source::Wgsl { source, .. } => naga_compile::parse_wgsl(source).ok()?,
                Source::Glsl { source, .. } => naga_compile::parse_glsl(source).ok()?,
                _ => return None,
            };
            naga_compile::immediates_register(&module)
        }
        #[cfg(not(feature = "naga"))]
        None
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
    fn declared_slots(&self) -> Result<Arc<Reflection>> {
        match self.binary_type {
            ShaderBinaryType::Spirv => reflect::reflect_spirv_slots(&self.code).map(Arc::new),
            _ => self.declared_reflection(),
        }
    }
    fn used_slots(&self) -> Result<Arc<Reflection>> {
        match self.binary_type {
            ShaderBinaryType::Spirv => reflect::reflect_spirv_slots_used(&self.code).map(Arc::new),
            _ => self.reflection(),
        }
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
fn check_16bit(blob: &ShaderBlob, capabilities: &crate::Capabilities, device: &str) -> Result<()> {
    if blob.uses_16bit_types() && !capabilities.shader_16bit {
        return Err(Error::Unsupported(format!("16-bit shader types (enable_16bit_types) need Capabilities::shader_16bit, which {device} lacks")));
    }
    Ok(())
}

/// What a blob needs from the device, checked when a pipeline is created
/// (`Device::pipeline_blob`): 16-bit types (`Capabilities::shader_16bit`) and 64-bit atomics
/// (`Capabilities::int64_atomics` and `int64_atomics_shared`). `int64_ops`: the D3D12 device
/// has `Int64ShaderOps` (DXIL only). MSL is not checked; on Metal the SPIR-V is checked before
/// it is translated (`spirv_cross_compile::to_msl_with`).
pub(crate) fn check_features(blob: &ShaderBlob, capabilities: &crate::Capabilities, int64_ops: bool, device: &str) -> Result<()> {
    check_16bit(blob, capabilities, device)?;
    match blob.binary_type {
        ShaderBinaryType::Spirv => check_int64_need(spirv_int64_atomics(&blob.code)?, capabilities, device),
        #[cfg(all(windows, feature = "d3d12"))]
        ShaderBinaryType::Dxil => check_dxil_int64(dxil_flags(&blob.code).unwrap_or(0), capabilities, int64_ops, device),
        _ => {
            let _ = int64_ops;
            Ok(())
        }
    }
}

/// One 64-bit integer atomic a SPIR-V module uses: its operation and where its memory is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Int64Atomic {
    /// The SPIR-V instruction, e.g. "OpAtomicUMin".
    pub op: &'static str,
    /// The memory, e.g. "a storage buffer" or "group-shared memory".
    pub memory: &'static str,
}

/// The 64-bit atomics capability a SPIR-V module needs (spec §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Int64Need {
    None,
    /// `Capabilities::int64_atomics`: atomics on storage buffers only.
    Buffer(Int64Atomic),
    /// `Capabilities::int64_atomics_min_max` (or `int64_atomics`): only unsigned min and max on
    /// storage buffers, their results unused.
    BufferMinMax(Int64Atomic),
    /// `Capabilities::int64_atomics_shared`: an atomic on group-shared memory, or on memory
    /// whose storage class the scan could not find.
    Shared(Int64Atomic),
}

/// `need` against the device's capabilities: the refusal names the first atomic that needs the
/// missing capability.
pub(crate) fn check_int64_need(need: Int64Need, capabilities: &crate::Capabilities, device: &str) -> Result<()> {
    let (atomic, name) = match need {
        Int64Need::None => return Ok(()),
        Int64Need::Buffer(a) if !capabilities.int64_atomics => (a, "int64_atomics"),
        Int64Need::BufferMinMax(a) if !capabilities.int64_atomics && !capabilities.int64_atomics_min_max => (a, "int64_atomics_min_max"),
        Int64Need::Shared(a) if !capabilities.int64_atomics_shared => (a, "int64_atomics_shared"),
        _ => return Ok(()),
    };
    Err(Error::Unsupported(format!("64-bit atomic {} on {} needs Capabilities::{name}, which {device} lacks", atomic.op, atomic.memory)))
}

/// SPIR-V capability Int64Atomics.
const INT64_ATOMICS: u32 = 12;
/// SPIR-V capabilities AtomicFloat64AddEXT and AtomicFloat64MinMaxEXT.
const ATOMIC_FLOAT64_ADD: u32 = 6034;
const ATOMIC_FLOAT64_MIN_MAX: u32 = 5613;

/// The name of an atomic instruction, OpAtomicLoad (227) to OpAtomicXor (242).
fn atomic_name(opcode: u32) -> Option<&'static str> {
    const NAMES: [&str; 16] = [
        "OpAtomicLoad", "OpAtomicStore", "OpAtomicExchange", "OpAtomicCompareExchange", "OpAtomicCompareExchangeWeak", "OpAtomicIIncrement", "OpAtomicIDecrement", "OpAtomicIAdd",
        "OpAtomicISub", "OpAtomicSMin", "OpAtomicUMin", "OpAtomicSMax", "OpAtomicUMax", "OpAtomicAnd", "OpAtomicOr", "OpAtomicXor",
    ];
    opcode.checked_sub(227).and_then(|i| NAMES.get(i as usize).copied())
}

/// The 64-bit integer atomics of a SPIR-V module (spec §4.2). A module without the
/// Int64Atomics capability needs nothing. Otherwise each atomic on a 64-bit integer is
/// classified by the storage class of its pointer's `OpTypePointer`: storage buffers
/// (`StorageBuffer`, `Uniform`, `PhysicalStorageBuffer`) need `int64_atomics`, `Workgroup`
/// and pointers whose type the scan can't find need `int64_atomics_shared`. Atomics on images
/// and 64-bit float atomics are refused (`Error::Unsupported`). The scan reads each word once
/// and stops at the end of the blob or at a malformed instruction.
pub(crate) fn spirv_int64_atomics(code: &[u8]) -> Result<Int64Need> {
    let mut words: Vec<u32> = spirv_words(code).collect();
    match words.first() {
        Some(0x0723_0203) => {}
        // A big-endian module: the same words, swapped.
        Some(0x0302_2307) => words.iter_mut().for_each(|w| *w = w.swap_bytes()),
        _ => return Ok(Int64Need::None),
    }
    let mut int64_atomics = false;
    for capability in spirv_capabilities(words.iter().copied()) {
        if capability == ATOMIC_FLOAT64_ADD || capability == ATOMIC_FLOAT64_MIN_MAX {
            return Err(Error::Unsupported(format!(
                "64-bit float atomics ({}) are not supported",
                if capability == ATOMIC_FLOAT64_ADD { "AtomicFloat64AddEXT" } else { "AtomicFloat64MinMaxEXT" }
            )));
        }
        int64_atomics |= capability == INT64_ATOMICS;
    }
    if !int64_atomics {
        return Ok(Int64Need::None);
    }
    // id -> integer width; pointer type id -> (storage class, pointee type); pointer id -> its type.
    let mut int_widths: HashMap<u32, u32> = HashMap::new();
    let mut pointer_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let (mut buffer, mut shared) = (None, None);
    // Unsigned min and max on storage buffers, by result id (they need only
    // `int64_atomics_min_max` if nothing reads their results).
    let mut min_max: Vec<(u32, Int64Atomic)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let head = words[i];
        let count = (head >> 16) as usize;
        let opcode = head & 0xffff;
        let Some(inst) = words.get(i..i + count).filter(|_| count > 0) else { break };
        let operand = |n: usize| inst.get(n).copied();
        match opcode {
            // OpTypeInt result width signedness
            21 => {
                if let (Some(id), Some(width)) = (operand(1), operand(2)) {
                    int_widths.insert(id, width);
                }
            }
            // OpTypePointer result class pointee
            32 => {
                if let (Some(id), Some(class), Some(pointee)) = (operand(1), operand(2), operand(3)) {
                    pointer_types.insert(id, (class, pointee));
                }
            }
            // The pointer producers: OpFunctionParameter, OpVariable, OpImageTexelPointer, the
            // access chains, OpCopyObject and OpBitcast (result type, result id, ...).
            55 | 59 | 60 | 65 | 66 | 67 | 70 | 83 | 124 => {
                if let (Some(ty), Some(id)) = (operand(1), operand(2)) {
                    if pointer_types.contains_key(&ty) {
                        pointers.insert(id, ty);
                    }
                }
            }
            _ => {}
        }
        if let Some(op) = atomic_name(opcode) {
            // OpAtomicStore has no result: its pointer is the first operand.
            let (result_type, pointer) = if opcode == 228 { (None, operand(1)) } else { (operand(1), operand(3)) };
            let class_and_pointee = pointer.and_then(|p| pointers.get(&p)).and_then(|t| pointer_types.get(t)).copied();
            // The width of the pointee, else of the result; an unknown store counts as 64-bit.
            let width = class_and_pointee.and_then(|(_, pointee)| int_widths.get(&pointee)).or_else(|| result_type.and_then(|t| int_widths.get(&t))).copied();
            if width.unwrap_or(64) == 64 {
                match class_and_pointee.map(|(class, _)| class) {
                    // Uniform, StorageBuffer, PhysicalStorageBuffer
                    Some(2 | 12 | 5349) => {
                        let atomic = Int64Atomic { op, memory: "a storage buffer" };
                        // OpAtomicUMin, OpAtomicUMax (result type, result, pointer, ...).
                        match operand(2) {
                            Some(result) if opcode == 237 || opcode == 239 => min_max.push((result, atomic)),
                            _ => {
                                buffer.get_or_insert(atomic);
                            }
                        }
                    }
                    // Workgroup
                    Some(4) => {
                        shared.get_or_insert(Int64Atomic { op, memory: "group-shared memory" });
                    }
                    // Image
                    Some(11) => return Err(Error::Unsupported(format!("64-bit atomic {op} on an image or typed buffer is not supported"))),
                    _ => {
                        shared.get_or_insert(Int64Atomic { op, memory: "memory of an unknown storage class" });
                    }
                }
            }
        }
        i += count;
    }
    // A min or max whose result another instruction reads (names and decorations aside) needs
    // `int64_atomics`.
    if !min_max.is_empty() && buffer.is_none() {
        let results: HashMap<u32, Int64Atomic> = min_max.iter().copied().collect();
        let mut i = 5;
        while i < words.len() {
            let count = (words[i] >> 16) as usize;
            let opcode = words[i] & 0xffff;
            let Some(inst) = words.get(i..i + count).filter(|_| count > 0) else { break };
            let defines = (opcode == 237 || opcode == 239) && inst.get(2).is_some_and(|r| results.contains_key(r));
            if !defines
                && !matches!(opcode, 5 | 6 | 71 | 72 | 332)
                && let Some(a) = inst[1..].iter().find_map(|w| results.get(w))
            {
                buffer = Some(*a);
                break;
            }
            i += count;
        }
    }
    let min_max = min_max.first().map(|(_, a)| Int64Need::BufferMinMax(*a));
    Ok(shared.map(Int64Need::Shared).or(buffer.map(Int64Need::Buffer)).or(min_max).unwrap_or(Int64Need::None))
}

/// The 64-bit atomic rules for DXIL (spec §4.2), from the SFI0 flags. The windows crate's
/// D3D_SHADER_REQUIRES_* constants are u32, widened against the 64-bit field. DXIL has no flag
/// for 64-bit atomics on plain buffers: those carry only INT64_OPS.
#[cfg(all(windows, feature = "d3d12"))]
fn check_dxil_int64(flags: u64, capabilities: &crate::Capabilities, int64_ops: bool, device: &str) -> Result<()> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_DESCRIPTOR_HEAP_RESOURCE, D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_GROUP_SHARED, D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_TYPED_RESOURCE,
        D3D_SHADER_REQUIRES_INT64_OPS,
    };
    let has = |flag: u32| flags & flag as u64 != 0;
    if has(D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_TYPED_RESOURCE) {
        return Err(Error::Unsupported("64-bit atomics on typed resources and images are not supported".into()));
    }
    if has(D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_GROUP_SHARED) && !capabilities.int64_atomics_shared {
        return Err(Error::Unsupported(format!("64-bit atomics on group-shared memory need Capabilities::int64_atomics_shared, which {device} lacks")));
    }
    if has(D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_DESCRIPTOR_HEAP_RESOURCE) && !capabilities.int64_atomics {
        return Err(Error::Unsupported(format!("64-bit atomics on descriptor-heap resources need Capabilities::int64_atomics, which {device} lacks")));
    }
    if has(D3D_SHADER_REQUIRES_INT64_OPS) && !int64_ops {
        return Err(Error::Unsupported(format!("64-bit integer operations (D3D_SHADER_REQUIRES_INT64_OPS) need Int64ShaderOps, which {device} lacks")));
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

/// Vulkan: SPIR-V declaring VulkanMemoryModel (or its device scope) needs the features of those
/// names. DXC declares it for ray tracing libraries with an intersection shader and RayTCurrent().
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn check_spirv_memory_model(words: impl IntoIterator<Item = u32>, memory_model: bool, device: &str) -> Result<()> {
    const VULKAN_MEMORY_MODEL: [u32; 2] = [5345, 5346];
    if !memory_model && spirv_capabilities(words).any(|c| VULKAN_MEMORY_MODEL.contains(&c)) {
        return Err(Error::Unsupported(format!("shaders with Vulkan's memory model (DXC asks for it with an intersection shader and RayTCurrent() in one library) need the vulkanMemoryModel and vulkanMemoryModelDeviceScope features, which {device} lacks")));
    }
    Ok(())
}

/// The DXIL container's SFI0 part has D3D_SHADER_REQUIRES_NATIVE_16BIT_OPS (0x40000).
fn dxil_uses_16bit(code: &[u8]) -> bool {
    const NATIVE_16BIT_OPS: u64 = 0x40000;
    dxil_flags(code).is_some_and(|f| f & NATIVE_16BIT_OPS != 0)
}

/// The D3D_SHADER_REQUIRES_* flags of a DXIL container's SFI0 part, if it has one.
fn dxil_flags(code: &[u8]) -> Option<u64> {
    let u32_at = |o: usize| code.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    if code.get(0..4) != Some(b"DXBC") {
        return None;
    }
    let parts = u32_at(28)?;
    // A corrupt count cannot make the scan outlast the offsets the blob can hold.
    let parts = parts.min(code.len().saturating_sub(32) / 4);
    (0..parts).filter_map(|p| u32_at(32 + p * 4)).find_map(|o| {
        if code.get(o..o + 4) != Some(b"SFI0") {
            return None;
        }
        code.get(o + 8..o + 16).map(|f| u64::from_le_bytes(f.try_into().unwrap()))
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
    match compile_hlsl_with(source, entry_point, profile, options, ShaderBinaryType::Spirv) {
        Err(Error::Unsupported(m)) if m.starts_with(BYTE_ADDRESS_REFUSAL) => reflect_hlsl_unchecked(source, entry_point, profile, options, false),
        blob => reflect_spirv(&blob?.code),
    }
}

/// The start of `refuse_byte_address_int64`'s message.
const BYTE_ADDRESS_REFUSAL: &str = "byte-address 64-bit atomics";

/// Reflection of HLSL whose SPIR-V `refuse_byte_address_int64` refuses: the names are right
/// even where the atomics are not, and the SPIR-V never runs.
fn reflect_hlsl_unchecked(source: &str, entry_point: &str, profile: &str, options: &CompileOptions, used: bool) -> Result<Reflection> {
    #[cfg(feature = "dxc")]
    {
        let spirv = dxc::compile_with_options(source, entry_point, profile, dxc::DxcOutput::Spirv, &[], options)?;
        if used { reflect_spirv_used(&spirv) } else { reflect_spirv(&spirv) }
    }
    #[cfg(not(feature = "dxc"))]
    {
        let _ = (source, entry_point, profile, options, used);
        Err(unsupported("HLSL", ShaderBinaryType::Spirv))
    }
}

/// Used view: [`reflect_hlsl`], only the resources the shader uses (what [`hlsl`] shaders
/// reflect).
pub fn reflect_hlsl_used(source: &str, entry_point: &str, profile: &str) -> Result<Reflection> {
    reflect_hlsl_used_with(source, entry_point, profile, &CompileOptions::default())
}

/// Used view: [`reflect_hlsl_with`], only the resources the shader uses (an unoptimized
/// compile also declares unused ones).
pub fn reflect_hlsl_used_with(source: &str, entry_point: &str, profile: &str, options: &CompileOptions) -> Result<Reflection> {
    match compile_hlsl_with(source, entry_point, profile, options, ShaderBinaryType::Spirv) {
        Err(Error::Unsupported(m)) if m.starts_with(BYTE_ADDRESS_REFUSAL) => reflect_hlsl_unchecked(source, entry_point, profile, options, true),
        blob => reflect_spirv_used(&blob?.code),
    }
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

/// What `entry_point` of WGSL (or, `glsl`, GLSL) source declares.
fn reflect_naga_source(source: &str, entry_point: &str, glsl: bool) -> Result<ShaderReflection> {
    #[cfg(feature = "naga")]
    {
        let mut module = if glsl { naga_compile::parse_glsl(source)? } else { naga_compile::parse_wgsl(source)? };
        naga_compile::remap_to_compushady(&mut module);
        info::reflect_naga_info(&module, entry_point)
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
    wgsl_with(source, entry_point, WgslOptions::default())
}

/// WGSL source compiled with `options` (naga's loop guard). The options belong to the shader:
/// its per-target cache uses them.
pub fn wgsl_with(source: impl Into<String>, entry_point: &str, options: WgslOptions) -> Shader {
    Shader::new(Source::Wgsl { source: source.into(), entry_point: entry_point.into(), options })
}

/// WGSL source with `override` declarations, each given its value now: `overrides` by name (or
/// by the decimal number of its `@id`), the others their defaults. This is WGSL's pipeline
/// constants, resolved when the shader is made: one source gives a [`Shader`] per set of
/// values, each compiled and cached like any other (HLSL has `CompileOptions::defines` for the
/// same purpose). An override without a value or a default, a name the shader does not
/// declare, or a value its type cannot hold is `Error::Shader`. `Error::Unsupported` without
/// the `naga` feature.
pub fn wgsl_overrides(source: &str, entry_point: &str, options: WgslOptions, overrides: &[(&str, f64)]) -> Result<Shader> {
    #[cfg(feature = "naga")]
    {
        Ok(wgsl_with(naga_compile::resolve_overrides(source, overrides)?, entry_point, options))
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = (source, entry_point, options, overrides);
        Err(unsupported("WGSL overrides", ShaderBinaryType::Spirv))
    }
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
                let (spirv, includes) = dxc::compile_recording(source, entry_point, profile, dxc::DxcOutput::SpirvInferredFormats, &[], options)?;
                refuse_byte_address_int64(source, &includes, entry_point, profile, options)?;
                return Ok((from_spirv(spirv.clone(), binary_type, "HLSL")?, Some(spirv)));
            }
            other => return Err(unsupported("HLSL", other)),
        };
        let (code, includes) = dxc::compile_recording(source, entry_point, profile, output, &[], options)?;
        if output == dxc::DxcOutput::Spirv {
            refuse_byte_address_int64(source, &includes, entry_point, profile, options)?;
        }
        let entry_point = (!profile.starts_with("lib_")).then(|| entry_point.to_string());
        Ok((ShaderBlob { binary_type, code, entry_point, workgroup_size: [0; 3] }, None))
    }
    #[cfg(not(feature = "dxc"))]
    {
        let _ = (source, entry_point, profile, options);
        Err(unsupported("HLSL", binary_type))
    }
}

/// Spec §4.4: DXC compiles `RWByteAddressBuffer::InterlockedMin64` and `InterlockedMax64` to
/// SPIR-V as a 32-bit atomic on a narrowed value, silently, and the module shows nothing of it.
/// HLSL compiled through SPIR-V is refused when its preprocessed text (includes inlined, macros
/// expanded) calls either. The preprocessor runs only when the source, one of the includes DXC
/// loaded (`includes`) or one of the options' defines contains "Interlocked".
#[cfg(feature = "dxc")]
pub(crate) fn refuse_byte_address_int64(source: &str, includes: &[(String, String)], entry_point: &str, profile: &str, options: &CompileOptions) -> Result<()> {
    let mentions = |text: &str| text.contains("Interlocked");
    if !mentions(source) && !includes.iter().any(|(_, text)| mentions(text)) && !options.defines.iter().any(|(name, value)| mentions(name) || mentions(value)) {
        return Ok(());
    }
    let text = dxc::preprocess(source, entry_point, profile, options)?;
    if let Some(method) = ["InterlockedMin64", "InterlockedMax64"].into_iter().find(|m| calls(&text, m)) {
        return Err(Error::Unsupported(format!(
            "{BYTE_ADDRESS_REFUSAL} ({method}) work only on D3D12: DXC compiles them to SPIR-V as 32-bit atomics. Use RWStructuredBuffer<uint64_t> with InterlockedMin/InterlockedMax"
        )));
    }
    Ok(())
}

/// `text` has the identifier `name` (not part of a longer one).
#[cfg(feature = "dxc")]
fn calls(text: &str, name: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.match_indices(name).any(|(at, _)| !text[..at].chars().next_back().is_some_and(ident) && !text[at + name.len()..].chars().next().is_some_and(ident))
}

/// Compile WGSL for `binary_type` now.
pub fn compile_wgsl(source: &str, entry_point: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    compile_naga(source, entry_point, binary_type, false, WgslOptions::default()).map(|(b, _)| b)
}

/// Compile a GLSL compute shader for `binary_type` now.
pub fn compile_glsl(source: &str, entry_point: &str, binary_type: ShaderBinaryType) -> Result<ShaderBlob> {
    compile_naga(source, entry_point, binary_type, true, WgslOptions::default()).map(|(b, _)| b)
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
fn from_module(mut module: naga::Module, entry_point: &str, binary_type: ShaderBinaryType, lang: &str, options: WgslOptions) -> Result<(ShaderBlob, Option<Vec<u8>>)> {
    naga_compile::remap_to_compushady(&mut module);
    match binary_type {
        ShaderBinaryType::Spirv => {
            let (code, entry, workgroup_size) = naga_compile::to_spirv_with(&module, entry_point, options)?;
            Ok((ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size }, None))
        }
        #[cfg(feature = "dxc")]
        ShaderBinaryType::Dxil => {
            // The push constants as scalars at the module's offsets: HLSL then has them where
            // the SPIR-V of the same source does, and the D3D12 backend has nothing to move.
            immediates::rewrite(&mut module, true);
            let (hlsl, entry, workgroup_size) = naga_compile::to_hlsl_with(&module, entry_point, options)?;
            let profile = naga_compile::hlsl_profile(&module, entry_point)?;
            // naga writes HLSL 2018 (a vector `?:` chooses per component, which 2021 refuses)
            // and its doubled parentheses set off DXC's warnings.
            let code = dxc::compile(&hlsl, &entry, profile, dxc::DxcOutput::Dxil, &["-HV", "2018", "-no-warnings"])?;
            Ok((ShaderBlob { binary_type, code, entry_point: Some(entry), workgroup_size }, None))
        }
        #[cfg(feature = "spirv-cross")]
        ShaderBinaryType::Msl | ShaderBinaryType::Glsl => {
            let (spirv, _, _) = naga_compile::to_spirv_with(&module, entry_point, options)?;
            Ok((from_spirv(spirv.clone(), binary_type, lang)?, Some(spirv)))
        }
        other => Err(unsupported(lang, other)),
    }
}

/// WGSL (or, `glsl`, GLSL) compiled for `binary_type`, with the SPIR-V MSL and GLSL are made
/// from. Answered from the shader cache ([`cache`]) when it has this compile.
fn compile_naga(source: &str, entry_point: &str, binary_type: ShaderBinaryType, glsl: bool, options: WgslOptions) -> Result<(ShaderBlob, Option<Vec<u8>>)> {
    #[cfg(feature = "naga")]
    {
        let key = cache::key(if glsl { "naga glsl" } else { "naga wgsl" }, |k| {
            k.str(&format!("{binary_type:?}")).str(source).str(entry_point);
            // Only a compile with options is keyed by them: the default's key is unchanged.
            if !options.loop_bounding {
                k.str("no loop bounding");
            }
            // DXIL is naga's HLSL compiled by the DXC that is loaded.
            #[cfg(feature = "dxc")]
            if binary_type == ShaderBinaryType::Dxil {
                k.str(dxc::identity().unwrap_or("no dxc"));
            }
        });
        let hit = cache::fetch(&key, |payload| {
            let mut entry = cache::Reader(payload);
            let code = entry.bytes()?.to_vec();
            let entry_point = match entry.u32()? {
                0 => None,
                _ => Some(entry.str()?.to_string()),
            };
            let workgroup_size = [entry.u32()?, entry.u32()?, entry.u32()?];
            let spirv = match entry.u32()? {
                0 => None,
                _ => Some(entry.bytes()?.to_vec()),
            };
            entry.end()?;
            Some((ShaderBlob { binary_type, code, entry_point, workgroup_size }, spirv))
        });
        if let Some(hit) = hit {
            return Ok(hit);
        }
        let module = if glsl { naga_compile::parse_glsl(source)? } else { naga_compile::parse_wgsl(source)? };
        let (blob, spirv) = from_module(module, entry_point, binary_type, if glsl { "GLSL" } else { "WGSL" }, options)?;
        if key.is_some() {
            let mut entry = cache::Writer::default().bytes(&blob.code).u32(blob.entry_point.is_some() as u32);
            if let Some(name) = &blob.entry_point {
                entry = entry.str(name);
            }
            entry = entry.u32(blob.workgroup_size[0]).u32(blob.workgroup_size[1]).u32(blob.workgroup_size[2]).u32(spirv.is_some() as u32);
            if let Some(spirv) = &spirv {
                entry = entry.bytes(spirv);
            }
            cache::store(&key, &entry.finish());
        }
        Ok((blob, spirv))
    }
    #[cfg(not(feature = "naga"))]
    {
        let _ = (source, entry_point, options);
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

    #[test]
    fn the_memory_model_needs_its_features() {
        let module = |capability: u32| [0x0723_0203, 0x0001_0500, 0, 1, 0, 2 << 16 | 17, 1, 2 << 16 | 17, capability, 3 << 16 | 14, 0, 1];
        for capability in [5345, 5346] {
            check_spirv_memory_model(module(capability), true, "test").unwrap();
            assert!(matches!(check_spirv_memory_model(module(capability), false, "test"), Err(Error::Unsupported(m)) if m.contains("vulkanMemoryModel")));
        }
        check_spirv_memory_model(module(4479), false, "test").unwrap();
    }

    // ---------------------------------------------------------------- 64-bit atomics

    #[cfg(feature = "dxc")]
    const VALUE_OF: &str = "uint64_t value_of(uint i) { uint h = i * 2654435761u; h ^= h >> 13; return ((uint64_t)(h & 0xffff) << 32) | i; }\n";
    /// Task 1's item 1: InterlockedMin, InterlockedAdd and InterlockedCompareExchange.
    #[cfg(feature = "dxc")]
    const STRUCTURED: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint64_t v = value_of(id.x);
    InterlockedMin(buf[id.x % 16], v);
    InterlockedAdd(buf[16], 0x100000001ull);
    uint64_t original;
    InterlockedCompareExchange(buf[17], 0xFFFFFF00ull + id.x, 0xFFFFFF00ull + id.x + 1, original);
}
";
    #[cfg(feature = "dxc")]
    const STRUCTURED_ADD: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedAdd(buf[id.x % 4], 0x100000001ull); }
";
    #[cfg(feature = "dxc")]
    const STRUCTURED_MIN: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedMin(buf[id.x % 4], value_of(id.x)); }
";
    #[cfg(feature = "dxc")]
    const SHARED_SCALAR: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
groupshared uint64_t gs;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (gi == 0) gs = 0xFFFFFFFFFFFFFFFFull;
    GroupMemoryBarrierWithGroupSync();
    InterlockedMin(gs, value_of(id.x));
    InterlockedAdd(gs, 0ull);
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0) buf[id.x / 64] = gs;
}
";
    #[cfg(feature = "dxc")]
    const SHARED_ARRAY: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
groupshared uint64_t ga[4];
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (gi < 4) ga[gi] = 0xFFFFFFFFFFFFFFFFull;
    GroupMemoryBarrierWithGroupSync();
    InterlockedMin(ga[gi % 4], value_of(id.x));
    InterlockedAdd(ga[(gi + 1) % 4], 0ull);
    GroupMemoryBarrierWithGroupSync();
    if (gi < 4) buf[(id.x / 64) * 4 + gi] = ga[gi];
}
";
    /// 64-bit arithmetic without atomics.
    #[cfg(feature = "dxc")]
    const INT64_ARITH: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] = value_of(id.x) * 3; }
";
    #[cfg(feature = "dxc")]
    const ATOMIC32: &str = "RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedMin(buf[id.x % 16], id.x); }
";
    /// An Image-class 64-bit atomic in SPIR-V (OpImageTexelPointer); the typed flag in DXIL.
    #[cfg(feature = "dxc")]
    const IMAGE: &str = "[[vk::image_format(\"r64ui\")]] RWTexture2D<uint64_t> tex : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedMin(tex[uint2(id.x % 16, 0)], value_of(id.x)); }
";
    #[cfg(all(windows, feature = "d3d12", feature = "dxc"))]
    const TYPED: &str = "RWBuffer<uint64_t> tb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedMin(tb[id.x % 16], value_of(id.x)); }
";
    #[cfg(feature = "dxc")]
    const HEAP: &str = "[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint64_t> b = ResourceDescriptorHeap[0];
    InterlockedMin(b[id.x % 16], value_of(id.x));
}
";
    #[cfg(feature = "dxc")]
    const RAYGEN: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
[shader(\"raygeneration\")]
void rgen()
{
    uint i = DispatchRaysIndex().x;
    InterlockedMin(buf[i % 16], value_of(i));
    InterlockedAdd(buf[16], 0x100000001ull);
}
";
    #[cfg(feature = "dxc")]
    const MESH: &str = "RWStructuredBuffer<uint64_t> buf : register(u0);
struct V { float4 pos : SV_Position; };
[outputtopology(\"triangle\")]
[numthreads(64, 1, 1)]
void main(uint gi : SV_GroupIndex, out vertices V verts[3], out indices uint3 tris[1])
{
    SetMeshOutputCounts(3, 1);
    if (gi < 3) verts[gi].pos = float4(0, 0, 0, 1);
    if (gi == 0) tris[0] = uint3(0, 1, 2);
    InterlockedMin(buf[gi % 16], value_of(gi));
}
";
    #[cfg(feature = "dxc")]
    const BYTE_ADDRESS_BODY: &str = "RWByteAddressBuffer bab : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { bab.METHOD((id.x % 16) * 8, value_of(id.x)); }
";

    #[cfg(feature = "dxc")]
    fn hlsl_blob(body: &str, profile: &str, options: &CompileOptions, target: ShaderBinaryType) -> Result<ShaderBlob> {
        compile_hlsl_with(&format!("{VALUE_OF}{body}"), if profile.starts_with("lib_") { "" } else { "main" }, profile, options, target)
    }
    #[cfg(feature = "dxc")]
    fn need(body: &str, profile: &str, options: &CompileOptions) -> Result<Int64Need> {
        spirv_int64_atomics(&hlsl_blob(body, profile, options, ShaderBinaryType::Spirv).unwrap().code)
    }
    fn is_buffer(n: &Result<Int64Need>) -> bool {
        matches!(n, Ok(Int64Need::Buffer(Int64Atomic { memory: "a storage buffer", .. }) | Int64Need::BufferMinMax(Int64Atomic { memory: "a storage buffer", .. })))
    }
    fn is_shared(n: &Result<Int64Need>) -> bool {
        matches!(n, Ok(Int64Need::Shared(Int64Atomic { memory: "group-shared memory", .. })))
    }
    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
    /// Int64Atomics; %1 = OpTypeInt 64 0; %2 = OpTypePointer StorageBuffer %1;
    /// %3 = OpVariable %2 StorageBuffer; then `atomic`.
    fn storage_buffer_module(atomic: &[u32]) -> Vec<u32> {
        let mut body = Vec::new();
        body.extend(capability(1));
        body.extend(capability(INT64_ATOMICS));
        body.extend([(4 << 16) | 21, 1, 64, 0]);
        body.extend([(4 << 16) | 32, 2, 12, 1]);
        body.extend([(4 << 16) | 59, 2, 3, 12]);
        body.extend(atomic);
        module(&body)
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn buffer_atomics_need_int64_atomics() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let d = CompileOptions::default();
        let add = need(STRUCTURED_ADD, "cs_6_6", &d);
        assert!(is_buffer(&add), "{add:?}");
        assert!(matches!(add, Ok(Int64Need::Buffer(Int64Atomic { op: "OpAtomicIAdd", .. }))), "{add:?}");
        // A min whose result is unused needs only int64_atomics_min_max.
        let min = need(STRUCTURED_MIN, "cs_6_6", &d);
        assert!(matches!(min, Ok(Int64Need::BufferMinMax(Int64Atomic { op: "OpAtomicUMin", .. }))), "{min:?}");
        // All three of item 1, the descriptor heap, a raygen library and a mesh shader.
        for (body, profile) in [(STRUCTURED, "cs_6_6"), (HEAP, "cs_6_6"), (RAYGEN, "lib_6_6"), (MESH, "ms_6_6")] {
            let n = need(body, profile, &d);
            assert!(is_buffer(&n), "{profile}: {n:?}");
        }
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn groupshared_scalar_and_array_need_shared() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        for env in [None, Some(SpirvEnv::Vulkan1_2)] {
            let o = env.map_or_else(CompileOptions::default, |e| CompileOptions::default().spirv_env(e));
            // The scalar's pointer is the OpVariable; the array's is an OpAccessChain.
            for body in [SHARED_SCALAR, SHARED_ARRAY] {
                let n = need(body, "cs_6_6", &o);
                assert!(is_shared(&n), "{env:?}: {n:?}");
            }
        }
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn no_int64_atomics_is_none() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let d = CompileOptions::default();
        for body in [ATOMIC32, INT64_ARITH] {
            assert!(matches!(need(body, "cs_6_6", &d), Ok(Int64Need::None)));
        }
        assert!(matches!(spirv_int64_atomics(&compile_hlsl(FLOAT, "main", "cs_6_0", ShaderBinaryType::Spirv).unwrap().code), Ok(Int64Need::None)));
    }

    #[test]
    fn refused_kinds_by_hand() {
        // OpCapability AtomicFloat64AddEXT (and AtomicFloat64MinMaxEXT), with or without Int64Atomics.
        for c in [ATOMIC_FLOAT64_ADD, ATOMIC_FLOAT64_MIN_MAX] {
            let mut body = Vec::new();
            body.extend(capability(1));
            body.extend(capability(c));
            let r = spirv_int64_atomics(&words_to_bytes(&module(&body)));
            assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("64-bit float atomics")), "{r:?}");
        }
        // An Image-class pointer: %4 = OpTypePointer Image %1; %5 = OpImageTexelPointer %4 ...
        let mut body = Vec::new();
        body.extend(capability(1));
        body.extend(capability(INT64_ATOMICS));
        body.extend([(4 << 16) | 21, 1, 64, 0]);
        body.extend([(4 << 16) | 32, 4, 11, 1]);
        body.extend([(6 << 16) | 60, 4, 5, 9, 9, 9]);
        body.extend([(7 << 16) | 237, 1, 6, 5, 9, 9, 9]);
        let r = spirv_int64_atomics(&words_to_bytes(&module(&body)));
        assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("OpAtomicUMin") && m.contains("image")), "{r:?}");
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn refused_kinds() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        // DXC's [[vk::image_format("r64ui")]] RWTexture2D<uint64_t>: an Image-class atomic.
        let r = need(IMAGE, "cs_6_6", &CompileOptions::default());
        assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("image")), "{r:?}");
        // The pipeline check refuses it whatever the capabilities.
        let all = crate::Capabilities { int64_atomics: true, int64_atomics_shared: true, ..Default::default() };
        let blob = hlsl_blob(IMAGE, "cs_6_6", &CompileOptions::default(), ShaderBinaryType::Spirv).unwrap();
        assert!(matches!(check_features(&blob, &all, true, "test"), Err(Error::Unsupported(_))));
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn both_dxc_forms() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        // Uniform + BufferBlock (DXC's default) and StorageBuffer (vulkan1.2).
        const UNIFORM: u32 = 2;
        const STORAGE_BUFFER: u32 = 12;
        for (o, class) in [(CompileOptions::default(), UNIFORM), (CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_2), STORAGE_BUFFER)] {
            let blob = hlsl_blob(STRUCTURED, "cs_6_6", &o, ShaderBinaryType::Spirv).unwrap();
            // The form is the one this case is about: an OpTypePointer of that class exists.
            let words: Vec<u32> = spirv_words(&blob.code).collect();
            let mut i = 5;
            let mut classes = Vec::new();
            while i < words.len() && words[i] >> 16 != 0 {
                if words[i] & 0xffff == 32 {
                    classes.push(words[i + 2]);
                }
                i += (words[i] >> 16) as usize;
            }
            assert!(classes.contains(&class), "{class} not in {classes:?}");
            let n = spirv_int64_atomics(&blob.code);
            assert!(is_buffer(&n), "{class}: {n:?}");
        }
    }

    #[test]
    fn weak_compare_exchange() {
        // %6 = OpAtomicCompareExchangeWeak %1 %3 scope equal unequal value comparator
        let m = storage_buffer_module(&[(9 << 16) | 231, 1, 6, 3, 9, 9, 9, 9, 9]);
        let n = spirv_int64_atomics(&words_to_bytes(&m));
        assert!(matches!(n, Ok(Int64Need::Buffer(Int64Atomic { op: "OpAtomicCompareExchangeWeak", memory: "a storage buffer" }))), "{n:?}");
        // OpAtomicStore (no result) on the same pointer, and the module big-endian.
        let m = storage_buffer_module(&[(5 << 16) | 228, 3, 9, 9, 9]);
        let big: Vec<u8> = m.iter().flat_map(|w| w.to_be_bytes()).collect();
        assert!(matches!(spirv_int64_atomics(&big), Ok(Int64Need::Buffer(Int64Atomic { op: "OpAtomicStore", .. }))));
        // A pointer the scan never saw produced needs the stricter capability.
        let m = storage_buffer_module(&[(7 << 16) | 237, 1, 6, 77, 9, 9, 9]);
        assert!(matches!(spirv_int64_atomics(&words_to_bytes(&m)), Ok(Int64Need::Shared(Int64Atomic { op: "OpAtomicUMin", .. }))));
    }

    #[test]
    fn malformed_spirv_is_safe() {
        let good = words_to_bytes(&storage_buffer_module(&[(7 << 16) | 237, 1, 6, 3, 9, 9, 9]));
        assert!(matches!(spirv_int64_atomics(&good), Ok(Int64Need::BufferMinMax(_))));
        // Every truncation, at every byte, returns without panicking.
        for len in 0..good.len() {
            let _ = spirv_int64_atomics(&good[..len]);
        }
        // Word counts of zero, and past the end, stop the scan.
        for bad in [0u32, 1, 50, 0xffff] {
            let m = storage_buffer_module(&[(bad << 16) | 237, 1, 6, 3, 9, 9, 9]);
            let _ = spirv_int64_atomics(&words_to_bytes(&m));
            let m = storage_buffer_module(&[(bad << 16) | 59, 2]);
            let _ = spirv_int64_atomics(&words_to_bytes(&m));
        }
        // An atomic cut short: no operands at all.
        let m = storage_buffer_module(&[(1 << 16) | 237]);
        let _ = spirv_int64_atomics(&words_to_bytes(&m));
        // Not SPIR-V, and garbage after a good header.
        assert!(matches!(spirv_int64_atomics(b"DXBC and more"), Ok(Int64Need::None)));
        let mut noise = module(&[(2 << 16) | 17, INT64_ATOMICS]);
        let mut x = 0x1234_5678u32;
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            noise.push(x);
        }
        let _ = spirv_int64_atomics(&words_to_bytes(&noise));
        // DXIL flags: a container with no SFI0, and a truncated one.
        assert_eq!(dxil_flags(b"DXBC"), None);
        let mut code = b"DXBC".to_vec();
        code.resize(28, 0);
        code.extend(1u32.to_le_bytes());
        code.extend(36u32.to_le_bytes());
        code.extend(b"SFI0");
        assert_eq!(dxil_flags(&code), None);
        code.extend([8, 0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0]);
        assert_eq!(dxil_flags(&code), Some(0x8000));
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn check_features_messages() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let d = CompileOptions::default();
        let buffer = hlsl_blob(STRUCTURED, "cs_6_6", &d, ShaderBinaryType::Spirv).unwrap();
        let shared = hlsl_blob(SHARED_ARRAY, "cs_6_6", &d, ShaderBinaryType::Spirv).unwrap();
        let none = crate::Capabilities::default();
        let buffers = crate::Capabilities { int64_atomics: true, ..Default::default() };
        let all = crate::Capabilities { int64_atomics: true, int64_atomics_shared: true, ..Default::default() };
        let r = check_features(&buffer, &none, false, "test device");
        assert!(
            matches!(&r, Err(Error::Unsupported(m)) if m == "64-bit atomic OpAtomicIAdd on a storage buffer needs Capabilities::int64_atomics, which test device lacks"),
            "{r:?}"
        );
        // A min alone needs int64_atomics_min_max; the add still needs int64_atomics.
        let min = hlsl_blob(STRUCTURED_MIN, "cs_6_6", &d, ShaderBinaryType::Spirv).unwrap();
        let min_max = crate::Capabilities { int64_atomics_min_max: true, ..Default::default() };
        let r = check_features(&min, &none, false, "test device");
        assert!(
            matches!(&r, Err(Error::Unsupported(m)) if m == "64-bit atomic OpAtomicUMin on a storage buffer needs Capabilities::int64_atomics_min_max, which test device lacks"),
            "{r:?}"
        );
        check_features(&min, &min_max, false, "test device").unwrap();
        check_features(&min, &buffers, false, "test device").unwrap();
        assert!(matches!(check_features(&buffer, &min_max, false, "test device"), Err(Error::Unsupported(_))));
        check_features(&buffer, &buffers, false, "test device").unwrap();
        let r = check_features(&shared, &buffers, false, "test device");
        assert!(
            matches!(&r, Err(Error::Unsupported(m)) if m == "64-bit atomic OpAtomicUMin on group-shared memory needs Capabilities::int64_atomics_shared, which test device lacks"),
            "{r:?}"
        );
        check_features(&buffer, &all, false, "test device").unwrap();
        check_features(&shared, &all, false, "test device").unwrap();
        // Nothing 64-bit-atomic needs nothing.
        check_features(&hlsl_blob(ATOMIC32, "cs_6_6", &d, ShaderBinaryType::Spirv).unwrap(), &none, false, "test device").unwrap();
    }

    #[cfg(all(feature = "dxc", feature = "spirv-cross"))]
    #[test]
    fn msl_path_refuses_cleanly() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let d = CompileOptions::default();
        let buffer = hlsl_blob(STRUCTURED, "cs_6_6", &d, ShaderBinaryType::Spirv).unwrap();
        let r = spirv_cross_compile::to_msl_with(&buffer.code, false);
        assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("Capabilities::int64_atomics,") && m.contains("Metal")), "{r:?}");
        let shared = hlsl_blob(SHARED_SCALAR, "cs_6_6", &d, ShaderBinaryType::Spirv).unwrap();
        let r = spirv_cross_compile::to_msl_with(&shared.code, true);
        assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("Capabilities::int64_atomics_shared")), "{r:?}");
        // The same through compile_hlsl for MSL, before SPIRV-Cross's exception.
        let r = hlsl_blob(STRUCTURED, "cs_6_6", &d, ShaderBinaryType::Msl);
        assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("Capabilities::int64_atomics")), "{r:?}");
        // 32-bit atomics still translate.
        hlsl_blob(ATOMIC32, "cs_6_6", &d, ShaderBinaryType::Msl).unwrap();
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn byte_address_refused_for_spirv() {
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let refused = |r: Result<ShaderBlob>, method: &str| matches!(&r, Err(Error::Unsupported(m)) if m.starts_with(BYTE_ADDRESS_REFUSAL) && m.contains(method) && m.contains("RWStructuredBuffer<uint64_t>"));
        let mut targets = vec![ShaderBinaryType::Spirv];
        if cfg!(feature = "spirv-cross") {
            targets.push(ShaderBinaryType::Glsl);
        }
        let d = CompileOptions::default();
        for method in ["InterlockedMin64", "InterlockedMax64"] {
            let direct = BYTE_ADDRESS_BODY.replace("METHOD", method);
            let defined = format!("#define ATOMIC {method}\n{}", BYTE_ADDRESS_BODY.replace("METHOD", "ATOMIC"));
            let pasted = format!("#define CAT(a, b) a##b\n{}", BYTE_ADDRESS_BODY.replace("METHOD", &format!("CAT(Interlocked, {})", &method[11..])));
            let by_option = BYTE_ADDRESS_BODY.replace("METHOD", "ATOMIC");
            let option = CompileOptions::default().define("ATOMIC", method);
            // Through an include: the main source never says "Interlocked".
            let include = format!("{VALUE_OF}{}", BYTE_ADDRESS_BODY.replace("METHOD", method));
            let includes = CompileOptions::default().includes(IncludeMap::new([("atomics.hlsl", include.as_str())]));
            for &t in &targets {
                assert!(refused(hlsl_blob(&direct, "cs_6_6", &d, t), method), "direct {method} {t:?}");
                assert!(refused(hlsl_blob(&defined, "cs_6_6", &d, t), method), "#define {method} {t:?}");
                assert!(refused(hlsl_blob(&pasted, "cs_6_6", &d, t), method), "## {method} {t:?}");
                assert!(refused(hlsl_blob(&by_option, "cs_6_6", &option, t), method), "option define {method} {t:?}");
                assert!(refused(compile_hlsl_with("#include \"atomics.hlsl\"\n", "main", "cs_6_6", &includes, t), method), "include {method} {t:?}");
            }
            // The SPIR-V target named explicitly is refused too.
            assert!(refused(hlsl_blob(&direct, "cs_6_6", &CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv), method));
            // DXIL is right, and accepted.
            if cfg!(windows) {
                hlsl_blob(&direct, "cs_6_6", &d, ShaderBinaryType::Dxil).unwrap();
                compile_hlsl_with("#include \"atomics.hlsl\"\n", "main", "cs_6_6", &includes, ShaderBinaryType::Dxil).unwrap();
            }
            // Reflection still works: the SPIR-V is only read for names.
            let r = reflect_hlsl(&format!("{VALUE_OF}{direct}"), "main", "cs_6_6").unwrap();
            assert!(r.get("bab").is_some());
            let shader = hlsl(format!("{VALUE_OF}{direct}"), "main", "cs_6_6");
            assert!(shader.reflect().unwrap().get("bab").is_some());
        }
        // Mentions that are not calls: a comment, a longer identifier, and a 32-bit InterlockedMin.
        let fine = "RWByteAddressBuffer bab : register(u0);
// bab.InterlockedMin64(0, 1) is D3D12-only
static const uint MyInterlockedMin64Count = 1;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { uint o; bab.InterlockedMin(0, id.x + MyInterlockedMin64Count, o); }
";
        for &t in &targets {
            compile_hlsl_with(fine, "main", "cs_6_6", &d, t).unwrap();
        }
    }

    #[cfg(feature = "dxc")]
    #[test]
    fn calls_needs_a_whole_identifier() {
        assert!(calls("bab.InterlockedMin64(0, 1);", "InterlockedMin64"));
        assert!(calls("InterlockedMin64", "InterlockedMin64"));
        assert!(!calls("MyInterlockedMin64", "InterlockedMin64"));
        assert!(!calls("InterlockedMin64x", "InterlockedMin64"));
        assert!(!calls("InterlockedMin", "InterlockedMin64"));
    }

    #[cfg(all(windows, feature = "d3d12", feature = "dxc"))]
    #[test]
    fn dxil_flags_per_blob() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_DESCRIPTOR_HEAP_RESOURCE as HEAP_ATOMIC, D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_GROUP_SHARED as SHARED,
            D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_TYPED_RESOURCE as TYPED_ATOMIC, D3D_SHADER_REQUIRES_INT64_OPS as INT64, D3D_SHADER_REQUIRES_RESOURCE_DESCRIPTOR_HEAP_INDEXING as HEAP_INDEXING,
        };
        if !dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let w = |f: u32| f as u64;
        let mask = w(INT64 | SHARED | TYPED_ATOMIC | HEAP_ATOMIC | HEAP_INDEXING);
        let d = CompileOptions::default();
        let byte_address = BYTE_ADDRESS_BODY.replace("METHOD", "InterlockedMin64");
        let cases = [
            ("structured", STRUCTURED, "cs_6_6", w(INT64)),
            ("byte-address", byte_address.as_str(), "cs_6_6", w(INT64)),
            ("lib_6_6", RAYGEN, "lib_6_6", w(INT64)),
            ("ms_6_6", MESH, "ms_6_6", w(INT64)),
            ("group-shared scalar", SHARED_SCALAR, "cs_6_6", w(INT64 | SHARED)),
            ("group-shared array", SHARED_ARRAY, "cs_6_6", w(INT64 | SHARED)),
            ("heap", HEAP, "cs_6_6", w(INT64 | HEAP_INDEXING | HEAP_ATOMIC)),
            ("typed", TYPED, "cs_6_6", w(INT64 | TYPED_ATOMIC)),
            ("64-bit arithmetic", INT64_ARITH, "cs_6_6", w(INT64)),
            ("32-bit atomic", ATOMIC32, "cs_6_6", 0),
        ];
        let none = crate::Capabilities::default();
        let buffers = crate::Capabilities { int64_atomics: true, ..Default::default() };
        let all = crate::Capabilities { int64_atomics: true, int64_atomics_shared: true, ..Default::default() };
        for (name, body, profile, want) in cases {
            let blob = hlsl_blob(body, profile, &d, ShaderBinaryType::Dxil).unwrap();
            let flags = dxil_flags(&blob.code).unwrap_or(0);
            assert_eq!(flags & mask, want, "{name}: {flags:#x}");
            // The rules (spec §4.2): typed refused; group-shared needs int64_atomics_shared;
            // the heap needs int64_atomics; INT64_OPS needs Int64ShaderOps.
            let r = check_features(&blob, &all, true, "test");
            if name == "typed" {
                assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("typed")), "{name}: {r:?}");
                continue;
            }
            r.unwrap();
            let r = check_features(&blob, &buffers, true, "test");
            assert_eq!(r.is_err(), want & w(SHARED) != 0, "{name}: {r:?}");
            if want & w(SHARED) != 0 {
                assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("Capabilities::int64_atomics_shared")), "{name}: {r:?}");
            }
            if want & w(HEAP_ATOMIC) != 0 {
                let r = check_features(&blob, &none, true, "test");
                assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("Capabilities::int64_atomics,") || m.contains("Capabilities::int64_atomics ")), "{name}: {r:?}");
            }
            let r = check_features(&blob, &all, false, "test");
            assert_eq!(r.is_err(), want & w(INT64) != 0, "{name}: {r:?}");
            if want & w(INT64) != 0 {
                assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("Int64ShaderOps")), "{name}: {r:?}");
            }
        }
    }
}
