//! Runtime loader for the DirectX Shader Compiler (`dxcompiler`), through its COM ABI.
//!
//! DXC is C++ and is not linked: the shared library is located at runtime
//! (`COMPUSHADY_DXC_PATH`, next to the executable/Python package, or the system search path).

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::OnceLock;

use super::diagnostics::{SOURCE_NAME, normalize_include_path, parse_clang, shader_error};
use super::options::{CompileOptions, Optimization, SpirvEnv};
use crate::{Error, Result};

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_DXC_COMPILER: Guid = Guid(0x73e22d93, 0xe6ce, 0x47f3, [0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0]);
const IID_IDXC_COMPILER3: Guid = Guid(0x228b4687, 0x5a6a, 0x4730, [0x90, 0x0c, 0x97, 0x02, 0xb2, 0x20, 0x3f, 0x54]);
const IID_IDXC_RESULT: Guid = Guid(0x58346cda, 0xdde7, 0x4497, [0x94, 0x61, 0x6f, 0x87, 0xaf, 0x5e, 0x06, 0x59]);
const CLSID_DXC_VALIDATOR: Guid = Guid(0x8ca3e215, 0xf728, 0x4cf3, [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1]);
const IID_IDXC_VALIDATOR: Guid = Guid(0xa6e82bd2, 0x1fd7, 0x4826, [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a]);

type CreateInstance = unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> i32;

/// Number of `IUnknown` vtable slots before an interface's own methods. DXC builds whose
/// non-Windows `IUnknown` declares a virtual destructor have two more; override with
/// `COMPUSHADY_DXC_iunknown_slots()` if a DXC build needs it.
fn iunknown_slots() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| std::env::var("COMPUSHADY_DXC_IUNKNOWN_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

#[cfg(windows)]
type WChar = u16;
#[cfg(not(windows))]
type WChar = u32;

fn wide(s: &str) -> Vec<WChar> {
    s.chars().map(|c| c as WChar).chain(std::iter::once(0)).collect()
}

#[repr(C)]
struct DxcBuffer {
    ptr: *const c_void,
    size: usize,
    encoding: u32,
}

struct Dxc {
    _lib: libloading::Library,
    create: CreateInstance,
    _dxil: Option<libloading::Library>,
    validator_create: Option<CreateInstance>,
    /// Where the compiler was loaded from (error messages).
    path: PathBuf,
}

// The library handles are only used to keep function pointers alive.
unsafe impl Send for Dxc {}
unsafe impl Sync for Dxc {}

/// DXC's name for the main source when no file name is passed (diagnostics say `hlsl.hlsl`).
const DXC_DEFAULT_NAME: &str = "hlsl.hlsl";

/// A file name from DXC's output as diagnostics report it: normalized, and the unnamed main
/// source as `<source>`.
fn dxc_file(file: &str, named: bool) -> String {
    let file = normalize_include_path(file);
    if !named && file == DXC_DEFAULT_NAME { SOURCE_NAME.to_string() } else { file }
}

fn lib_names() -> (&'static str, &'static str) {
    if cfg!(windows) {
        ("dxcompiler.dll", "dxil.dll")
    } else if cfg!(target_vendor = "apple") {
        ("libdxcompiler.dylib", "libdxil.dylib")
    } else {
        ("libdxcompiler.so", "libdxil.so")
    }
}

/// Where DXC may be, in search order: `COMPUSHADY_DXC_PATH`, `COMPUSHADY_LIB_DIR` (the Python
/// package), next to the executable, the copy downloaded at build time (`dxc-download`
/// feature), then the system search path (on Windows resolved to files, so each one can be
/// checked for a `dxil.dll` beside it).
fn candidates(name: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(dir) = std::env::var("COMPUSHADY_LIB_DIR") {
        v.push(PathBuf::from(dir).join(name));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            v.push(dir.join(name));
        }
    }
    if let Some(dir) = option_env!("COMPUSHADY_DXC_BUILD_DIR") {
        v.push(PathBuf::from(dir).join(name));
    }
    if cfg!(windows) {
        // The loader's own search order, roughly: system directory, current directory, PATH.
        let mut dirs: Vec<PathBuf> = std::env::var_os("SystemRoot").map(|r| PathBuf::from(r).join("System32")).into_iter().collect();
        dirs.extend(std::env::current_dir().ok());
        dirs.extend(std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default());
        v.extend(dirs.into_iter().map(|d| d.join(name)).filter(|p| p.is_file()));
    }
    v.push(PathBuf::from(name));
    v
}

static DXC: OnceLock<std::result::Result<Dxc, String>> = OnceLock::new();

unsafe fn open(path: PathBuf, dxil: &str) -> std::result::Result<Dxc, String> {
    unsafe {
        let lib = libloading::Library::new(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let create: CreateInstance = *lib.get::<CreateInstance>(b"DxcCreateInstance\0").map_err(|e| format!("{}: {e}", path.display()))?;
        let dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let dxil_lib = libloading::Library::new(dir.join(dxil)).or_else(|_| libloading::Library::new(dxil)).ok();
        let validator_create = dxil_lib.as_ref().and_then(|l| l.get::<CreateInstance>(b"DxcCreateInstance\0").ok().map(|f| *f));
        Ok(Dxc { _lib: lib, create, _dxil: dxil_lib, validator_create, path })
    }
}

fn load() -> Result<&'static Dxc> {
    DXC.get_or_init(|| unsafe {
        let (compiler, dxil) = lib_names();
        // An explicit path is taken as given.
        if let Ok(p) = std::env::var("COMPUSHADY_DXC_PATH") {
            let p = PathBuf::from(p);
            return open(if p.is_dir() { p.join(compiler) } else { p }, dxil).map_err(|e| format!("unable to load dxcompiler from COMPUSHADY_DXC_PATH ({e})"));
        }
        let candidates = candidates(compiler);
        // On Windows a dxcompiler without dxil.dll beside it (the Vulkan SDK ships one) cannot
        // sign DXIL, which D3D12 needs: prefer one that has it, keep the others as a fallback
        // (enough for SPIR-V).
        if cfg!(windows) {
            for path in candidates.iter().filter(|p| p.parent().is_some_and(|d| d.join(dxil).is_file())) {
                if let Ok(dxc) = open(path.clone(), dxil) {
                    return Ok(dxc);
                }
            }
        }
        let mut last = String::from("not found");
        for path in candidates {
            match open(path, dxil) {
                Ok(dxc) => return Ok(dxc),
                Err(e) => last = e,
            }
        }
        Err(format!(
            "unable to load dxcompiler library ({last}); set COMPUSHADY_DXC_PATH, or keep compushady's default `dxc-download` feature on"
        ))
    })
    .as_ref()
    .map_err(|e| Error::Compiler(e.clone()))
}

/// Raw COM pointer with vtable access.
struct Com(*mut c_void);

impl Com {
    unsafe fn method<F: Copy>(&self, index: usize) -> F {
        unsafe {
            let vtable = *(self.0 as *const *const usize);
            let f = *vtable.add(index);
            std::mem::transmute_copy(&f)
        }
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.method(2);
                release(self.0);
            }
        }
    }
}

unsafe fn blob_bytes(blob: &Com) -> Vec<u8> {
    unsafe {
        let ptr: unsafe extern "system" fn(*mut c_void) -> *const u8 = blob.method(iunknown_slots());
        let size: unsafe extern "system" fn(*mut c_void) -> usize = blob.method(iunknown_slots() + 1);
        let (p, n) = (ptr(blob.0), size(blob.0));
        if p.is_null() { Vec::new() } else { std::slice::from_raw_parts(p, n).to_vec() }
    }
}

/// What DXC should produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxcOutput {
    Dxil,
    /// SPIR-V with compushady's binding shifts (t+1024, u+2048, s+3072).
    Spirv,
    /// SPIR-V for SPIRV-Cross (MSL/GLSL): as `Spirv` but with DXC's inferred storage image
    /// formats (GLSL needs them; the legacy module produced exactly this).
    SpirvInferredFormats,
}

/// The DXC arguments of `options`, appended after compushady's own in this fixed order (spec
/// §4): defines, `-HV`, 16-bit types, optimisation, SPIR-V target, debug info, `-WX`, `-Zpr`,
/// then the main file name (a positional argument). Empty for the defaults. `auto_env` is the
/// SPIR-V target `compile_with_options` picked by itself, used when `options.spirv_env` is `None`.
pub(crate) fn option_args(options: &CompileOptions, output: DxcOutput, auto_env: Option<SpirvEnv>) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    for (name, value) in &options.defines {
        args.push("-D".into());
        args.push(if value.is_empty() { name.clone() } else { format!("{name}={value}") });
    }
    if options.hlsl_version != 0 {
        args.push("-HV".into());
        args.push(options.hlsl_version.to_string());
    }
    if options.enable_16bit_types {
        args.push("-enable-16bit-types".into());
    }
    match options.optimization {
        Optimization::O0 => args.push("-O0".into()),
        Optimization::O1 => args.push("-O1".into()),
        Optimization::O2 => args.push("-O2".into()),
        Optimization::O3 => {}
    }
    if output != DxcOutput::Dxil {
        if let Some(env) = options.spirv_env {
            args.push(format!("-fspv-target-env={}", env.dxc_name()));
        }
    }
    if options.debug_info {
        match output {
            DxcOutput::Dxil => args.extend(["-Zi".to_string(), "-Qembed_debug".to_string()]),
            DxcOutput::Spirv => {
                args.push("-Zi".into());
                if options.spirv_env.or(auto_env).is_some_and(SpirvEnv::has_extended_debug_info) {
                    args.push("-fspv-debug=vulkan-with-source".into());
                }
            }
            DxcOutput::SpirvInferredFormats => {}
        }
    }
    if options.warnings_as_errors {
        args.push("-WX".into());
    }
    if options.row_major {
        args.push("-Zpr".into());
    }
    // With no name, no argument (spec §7), so `__FILE__` is DXC's "hlsl.hlsl" (user ruling 2026-11-29).
    if let Some(name) = &options.name {
        // A name starting with '-' would be read as an option; "./" keeps it a file, and
        // diagnostics strip it again (`normalize_include_path`).
        args.push(if name.starts_with('-') { format!("./{name}") } else { name.clone() });
    }
    args
}

/// Compile HLSL with DXC. `target` is a profile such as `cs_6_0`.
pub fn compile(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str]) -> Result<Vec<u8>> {
    compile_with_options(source, entry_point, target, output, extra_args, &CompileOptions::default())
}

/// [`compile`] with [`CompileOptions`].
pub fn compile_with_options(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<Vec<u8>> {
    // Newer-DXC flags: an older DXC that reports one as unknown gets it dropped and the
    // compile retried (the features they enable are then not available).
    let mut optional: Vec<&[&str]> = Vec::new();
    if output == DxcOutput::SpirvInferredFormats {
        optional.push(&["-fvk-bind-resource-heap", "4096", "0"]);
        // SM 6.6 SamplerDescriptorHeap (see compushady::SPIRV_SAMPLER_HEAP_BINDING)
        optional.push(&["-fvk-bind-sampler-heap", "4097", "0"]);
    }
    if output == DxcOutput::Spirv {
        // RWTexture2D<float4> & co. take the format of the bound view (as D3D12 does) instead of
        // an inferred Rgba32f that mismatches 8 bit textures.
        optional.push(&["-fspv-use-unknown-image-format"]);
        // SM 6.6 ResourceDescriptorHeap (see compushady::SPIRV_RESOURCE_HEAP_BINDING)
        optional.push(&["-fvk-bind-resource-heap", "4096", "0"]);
        // SM 6.6 SamplerDescriptorHeap (see compushady::SPIRV_SAMPLER_HEAP_BINDING)
        optional.push(&["-fvk-bind-sampler-heap", "4097", "0"]);
    }
    // Inline ray tracing in SPIR-V needs SPIR-V 1.4+ (VK_KHR_ray_query): target Vulkan 1.2, but
    // only for shaders that use it, so the rest keeps running on Vulkan 1.1 devices.
    // Ray tracing libraries (lib_*) need it too.
    let ray_query = output != DxcOutput::Dxil
        && (target.starts_with("lib_") || source.contains("RayQuery") || source.contains("RaytracingAccelerationStructure"));
    // Mesh and amplification shaders: below Vulkan 1.2 DXC emits SPV_NV_mesh_shader, which
    // VK_EXT_mesh_shader drivers (and SPIRV-Cross's Metal output) do not take.
    let mesh = output != DxcOutput::Dxil && (target.starts_with("ms_") || target.starts_with("as_"));
    let mut extra: Vec<&str> = extra_args.to_vec();
    // The automatic Vulkan 1.2 applies only when the caller chose no target (spec §3.2).
    let auto = (ray_query || mesh) && options.spirv_env.is_none() && !extra.iter().any(|a| a.starts_with("-fspv-target-env"));
    if auto {
        extra.push("-fspv-target-env=vulkan1.2");
    }
    let tail = option_args(options, output, auto.then_some(SpirvEnv::Vulkan1_2));
    let extra_args = &extra[..];
    loop {
        let flags: Vec<&str> = optional.iter().flat_map(|f| f.iter().copied()).collect();
        match compile_with(source, entry_point, target, output, extra_args, &flags, options, &tail) {
            Err(Error::Shader { message, diagnostics }) if message.starts_with("Unknown argument") => {
                let before = optional.len();
                optional.retain(|f| !message.contains(f[0]));
                if optional.len() == before {
                    return Err(Error::Shader { message, diagnostics });
                }
            }
            other => return other,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_with(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], optional: &[&str], options: &CompileOptions, tail: &[String]) -> Result<Vec<u8>> {
    let dxc = load()?;
    unsafe {
        let mut compiler = std::ptr::null_mut();
        let hr = (dxc.create)(&CLSID_DXC_COMPILER, &IID_IDXC_COMPILER3, &mut compiler);
        if hr < 0 || compiler.is_null() {
            return Err(Error::Compiler(format!("unable to create DXC compiler instance ({hr:#x})")));
        }
        let compiler = Com(compiler);

        let mut args: Vec<String> = if target.starts_with("lib_") {
            // Libraries export every [shader("...")] entry point.
            vec!["-T".into(), target.into()]
        } else {
            vec!["-E".into(), entry_point.into(), "-T".into(), target.into()]
        };
        if output != DxcOutput::Dxil {
            for a in [
                "-spirv",
                "-fvk-auto-shift-bindings",
                "-fvk-t-shift", "1024", "0",
                "-fvk-u-shift", "2048", "0",
                "-fvk-s-shift", "3072", "0",
                "-fvk-use-dx-layout",
                "-fvk-use-scalar-layout",
            ] {
                args.push(a.into());
            }
        }
        args.extend(optional.iter().map(|s| s.to_string()));
        args.extend(extra_args.iter().map(|s| s.to_string()));
        args.extend(tail.iter().cloned());
        let wide_args: Vec<Vec<WChar>> = args.iter().map(|a| wide(a)).collect();
        let arg_ptrs: Vec<*const WChar> = wide_args.iter().map(|a| a.as_ptr()).collect();

        let buffer = DxcBuffer { ptr: source.as_ptr() as *const c_void, size: source.len(), encoding: 65001 /* CP_UTF8 */ };
        type CompileFn = unsafe extern "system" fn(*mut c_void, *const DxcBuffer, *const *const WChar, u32, *mut c_void, *const Guid, *mut *mut c_void) -> i32;
        let compile: CompileFn = compiler.method(iunknown_slots());
        let mut result = std::ptr::null_mut();
        let hr = compile(compiler.0, &buffer, arg_ptrs.as_ptr(), arg_ptrs.len() as u32, std::ptr::null_mut(), &IID_IDXC_RESULT, &mut result);
        if hr < 0 || result.is_null() {
            return Err(Error::Compiler(format!("Unable to compile HLSL shader ({hr:#x})")));
        }
        let result = Com(result);
        // IDxcOperationResult: GetStatus, GetResult, GetErrorBuffer
        let get_status: unsafe extern "system" fn(*mut c_void, *mut i32) -> i32 = result.method(iunknown_slots());
        let get_result: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 = result.method(iunknown_slots() + 1);
        let get_errors: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 = result.method(iunknown_slots() + 2);
        let mut status = 0i32;
        get_status(result.0, &mut status);
        if status < 0 {
            let mut errors = std::ptr::null_mut();
            get_errors(result.0, &mut errors);
            let message = if errors.is_null() {
                format!("Unable to compile HLSL shader ({status:#x})")
            } else {
                String::from_utf8_lossy(&blob_bytes(&Com(errors))).trim_end_matches('\0').to_string()
            };
            let diagnostics = parse_clang(&message, &|f| dxc_file(f, options.name.is_some()));
            return Err(shader_error(message, diagnostics));
        }
        let mut blob = std::ptr::null_mut();
        get_result(result.0, &mut blob);
        if blob.is_null() {
            return Err(Error::Compiler("DXC returned no output".into()));
        }
        let blob = Com(blob);
        if output == DxcOutput::Dxil {
            validate_in_place(dxc, &blob);
        }
        let code = blob_bytes(&blob);
        // A DXIL container keeps its validation hash at bytes 4..20: all zeros means nobody
        // signed it, and D3D12 would reject it later with an unhelpful E_INVALIDARG.
        if output == DxcOutput::Dxil && code.get(0..4) == Some(b"DXBC") && code.get(4..20).is_some_and(|h| h.iter().all(|b| *b == 0)) {
            let (_, dxil) = lib_names();
            return Err(Error::Compiler(format!(
                "DXC produced unsigned DXIL, which D3D12 rejects: {dxil} (the DXC validator) was not found next to {} or could not sign the shader. Use a DXC release that ships {dxil} and set COMPUSHADY_DXC_PATH to its folder, or keep compushady's default `dxc-download` feature on (the DXC in the Vulkan SDK has no {dxil}).",
                if dxc.path.parent().is_some_and(|p| !p.as_os_str().is_empty()) { dxc.path.display().to_string() } else { format!("{} (found on the library search path)", dxc.path.display()) }
            )));
        }
        Ok(code)
    }
}

/// Sign DXIL with `dxil` (the validator), as the legacy module did; unsigned DXIL is
/// rejected by D3D12 unless experimental features are on.
unsafe fn validate_in_place(dxc: &Dxc, blob: &Com) {
    let Some(create) = dxc.validator_create else { return };
    unsafe {
        let mut validator = std::ptr::null_mut();
        if create(&CLSID_DXC_VALIDATOR, &IID_IDXC_VALIDATOR, &mut validator) < 0 || validator.is_null() {
            return;
        }
        let validator = Com(validator);
        let validate: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut *mut c_void) -> i32 = validator.method(iunknown_slots());
        let mut out = std::ptr::null_mut();
        validate(validator.0, blob.0, 1 /* DxcValidatorFlags_InPlaceEdit */, &mut out);
        drop(Com(out));
    }
}

/// True when a DXC library can be loaded.
pub fn available() -> bool {
    load().is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::{CompileOptions, Optimization, SpirvEnv};

    #[test]
    fn default_options_add_no_arguments() {
        for output in [DxcOutput::Dxil, DxcOutput::Spirv, DxcOutput::SpirvInferredFormats] {
            assert!(option_args(&CompileOptions::default(), output, None).is_empty());
            assert!(option_args(&CompileOptions::default(), output, Some(SpirvEnv::Vulkan1_2)).is_empty());
        }
    }

    #[test]
    fn arguments_in_their_fixed_order() {
        let o = CompileOptions::default()
            .define("A", "1")
            .define("B", "")
            .name("passes/x.hlsl")
            .hlsl_version(2018)
            .enable_16bit_types()
            .optimization(Optimization::O0)
            .debug_info()
            .warnings_as_errors()
            .row_major()
            .spirv_env(SpirvEnv::Vulkan1_3);
        assert_eq!(
            option_args(&o, DxcOutput::Spirv, None),
            ["-D", "A=1", "-D", "B", "-HV", "2018", "-enable-16bit-types", "-O0", "-fspv-target-env=vulkan1.3", "-Zi", "-fspv-debug=vulkan-with-source", "-WX", "-Zpr", "passes/x.hlsl"]
        );
        assert_eq!(
            option_args(&o, DxcOutput::Dxil, None),
            ["-D", "A=1", "-D", "B", "-HV", "2018", "-enable-16bit-types", "-O0", "-Zi", "-Qembed_debug", "-WX", "-Zpr", "passes/x.hlsl"]
        );
        // MSL and GLSL come from this SPIR-V through SPIRV-Cross: no debug info.
        assert_eq!(
            option_args(&o, DxcOutput::SpirvInferredFormats, None),
            ["-D", "A=1", "-D", "B", "-HV", "2018", "-enable-16bit-types", "-O0", "-fspv-target-env=vulkan1.3", "-WX", "-Zpr", "passes/x.hlsl"]
        );
    }

    #[test]
    fn names_that_look_like_options_stay_files() {
        assert_eq!(option_args(&CompileOptions::default().name("-WX.hlsl"), DxcOutput::Dxil, None), ["./-WX.hlsl"]);
    }

    #[test]
    fn spirv_debug_info_follows_the_target() {
        let o = CompileOptions::default().debug_info();
        assert_eq!(option_args(&o, DxcOutput::Spirv, None), ["-Zi"]);
        assert_eq!(option_args(&o, DxcOutput::Spirv, Some(SpirvEnv::Vulkan1_2)), ["-Zi", "-fspv-debug=vulkan-with-source"]);
        let explicit = o.clone().spirv_env(SpirvEnv::Vulkan1_1);
        assert_eq!(option_args(&explicit, DxcOutput::Spirv, Some(SpirvEnv::Vulkan1_2)), ["-fspv-target-env=vulkan1.1", "-Zi"]);
    }

    #[test]
    fn optimization_levels() {
        for (level, flag) in [(Optimization::O0, Some("-O0")), (Optimization::O1, Some("-O1")), (Optimization::O2, Some("-O2")), (Optimization::O3, None)] {
            let args = option_args(&CompileOptions::default().optimization(level), DxcOutput::Dxil, None);
            assert_eq!(args.first().map(String::as_str), flag);
        }
    }
}
