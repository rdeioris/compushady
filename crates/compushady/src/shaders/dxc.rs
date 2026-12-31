//! Runtime loader for the DirectX Shader Compiler (`dxcompiler`), through its COM ABI.
//!
//! DXC is C++ and is not linked: the shared library is located at runtime
//! (`COMPUSHADY_DXC_PATH`, next to the executable/Python package, or the system search path).
//! `#include`s go through an `IDxcIncludeHandler` implemented in Rust over [`IncludeResolver`].

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::cache;
use super::diagnostics::{SOURCE_NAME, normalize_include_path, parse_clang, shader_error};
use super::options::{CompileOptions, IncludeResolver, Optimization, SpirvEnv};
use crate::{Error, Result};

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_DXC_COMPILER: Guid = Guid(0x73e22d93, 0xe6ce, 0x47f3, [0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0]);
const IID_IDXC_COMPILER3: Guid = Guid(0x228b4687, 0x5a6a, 0x4730, [0x90, 0x0c, 0x97, 0x02, 0xb2, 0x20, 0x3f, 0x54]);
const IID_IDXC_RESULT: Guid = Guid(0x58346cda, 0xdde7, 0x4497, [0x94, 0x61, 0x6f, 0x87, 0xaf, 0x5e, 0x06, 0x59]);
const CLSID_DXC_VALIDATOR: Guid = Guid(0x8ca3e215, 0xf728, 0x4cf3, [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1]);
const IID_IDXC_VALIDATOR: Guid = Guid(0xa6e82bd2, 0x1fd7, 0x4826, [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a]);
const IID_IDXC_VERSION_INFO: Guid = Guid(0xb04f5b50, 0x2059, 0x4f12, [0xa8, 0xff, 0xa1, 0xe0, 0xcd, 0xe1, 0xcc, 0x7e]);
const IID_IDXC_VERSION_INFO2: Guid = Guid(0xfb6904c4, 0x42f0, 0x4b62, [0x9c, 0x46, 0x98, 0x3a, 0xf7, 0xda, 0x7c, 0x83]);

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

// ------------------------------------------------------------------------- include handler

const IID_IUNKNOWN: Guid = Guid(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
const IID_IDXC_INCLUDE_HANDLER: Guid = Guid(0x7f61fc7d, 0x950d, 0x467f, [0xb3, 0xe3, 0x3c, 0x02, 0xfb, 0x49, 0x18, 0x7c]);
const CLSID_DXC_LIBRARY: Guid = Guid(0x6245d6af, 0x66e0, 0x48fd, [0x80, 0xb4, 0x4d, 0x27, 0x17, 0x96, 0x74, 0x8c]);
const IID_IDXC_LIBRARY: Guid = Guid(0xe5204dc7, 0xd18c, 0x4c3c, [0xbd, 0xfb, 0x85, 0x16, 0x73, 0x98, 0x0f, 0xe7]);
const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;

/// An `IDxcIncludeHandler` implemented in Rust, one per compile so concurrent compiles share
/// nothing (spec §4). DXC sees a pointer to this struct as the COM object, so `vtable` stays the
/// first field. The compile that creates it owns it (through [`OwnedHandler`]): the reference
/// count never frees it.
#[repr(C)]
struct IncludeHandler {
    vtable: *const usize,
    refs: AtomicU32,
    slots: Vec<usize>,
    create: CreateInstance,
    resolver: Option<Arc<dyn IncludeResolver>>,
    /// Every file handed to DXC, by normalized path (first load only).
    loaded: Mutex<Vec<(String, String)>>,
    /// Every path the resolver had no file for (DXC may then try the next include directory).
    missed: Mutex<Vec<String>>,
}

/// The files DXC asked its include handler for during a compile: what it depends on besides
/// the source and the arguments.
#[derive(Default)]
struct Asked {
    /// `(normalized path, text)` of the files it was given.
    loaded: Vec<(String, String)>,
    /// The paths that had no file.
    missed: Vec<String>,
}

impl Asked {
    /// Add what a later attempt of the same compile asked for.
    fn merge(&mut self, other: Asked) {
        for file in other.loaded {
            if !self.loaded.iter().any(|(p, _)| *p == file.0) {
                self.loaded.push(file);
            }
        }
        for path in other.missed {
            if !self.missed.contains(&path) {
                self.missed.push(path);
            }
        }
    }
}

/// The compile's handle on its [`IncludeHandler`]. Dropping it frees the handler, unless DXC
/// still holds a reference (it releases every one it takes before `Compile` returns): then the
/// handler is leaked rather than freed under it.
struct OwnedHandler(*mut IncludeHandler);

impl OwnedHandler {
    fn new(create: CreateInstance, resolver: Option<Arc<dyn IncludeResolver>>) -> Self {
        let mut slots = vec![
            handler_query_interface as *const () as usize,
            handler_add_ref as *const () as usize,
            handler_release as *const () as usize,
        ];
        // DXC builds whose IUnknown has a virtual destructor expect its two slots here.
        while slots.len() < iunknown_slots() {
            slots.push(handler_destructor as *const () as usize);
        }
        slots.push(handler_load_source as *const () as usize);
        let mut handler = Box::new(IncludeHandler { vtable: std::ptr::null(), refs: AtomicU32::new(1), slots, create, resolver, loaded: Mutex::default(), missed: Mutex::default() });
        handler.vtable = handler.slots.as_ptr();
        Self(Box::into_raw(handler))
    }

    fn as_com(&self) -> *mut c_void {
        self.0 as *mut c_void
    }

    /// What DXC asked for so far, taken out of the handler.
    fn take_asked(&self) -> Asked {
        let handler = unsafe { &*self.0 };
        Asked {
            loaded: std::mem::take(&mut *handler.loaded.lock().unwrap_or_else(|e| e.into_inner())),
            missed: std::mem::take(&mut *handler.missed.lock().unwrap_or_else(|e| e.into_inner())),
        }
    }
}

/// Handlers leaked because DXC still held a reference when the compile ended (tests check it
/// stays 0).
#[cfg(test)]
static LEAKED_HANDLERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Drop for OwnedHandler {
    fn drop(&mut self) {
        let refs = unsafe { (*self.0).refs.load(Ordering::SeqCst) };
        if refs == 1 {
            drop(unsafe { Box::from_raw(self.0) });
            return;
        }
        #[cfg(test)]
        LEAKED_HANDLERS.fetch_add(1, Ordering::SeqCst);
        debug_assert_eq!(refs, 1, "DXC kept a reference to the include handler after the compile; leaking it");
    }
}

unsafe extern "system" fn handler_query_interface(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> i32 {
    unsafe {
        if out.is_null() {
            return E_FAIL;
        }
        if !iid.is_null() && (*iid == IID_IUNKNOWN || *iid == IID_IDXC_INCLUDE_HANDLER) {
            handler_add_ref(this);
            *out = this;
            S_OK
        } else {
            *out = std::ptr::null_mut();
            E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn handler_add_ref(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const IncludeHandler)).refs.fetch_add(1, Ordering::SeqCst) + 1 }
}

unsafe extern "system" fn handler_release(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const IncludeHandler)).refs.fetch_sub(1, Ordering::SeqCst).saturating_sub(1) }
}

unsafe extern "system" fn handler_destructor(_this: *mut c_void) {}

unsafe fn from_wide(p: *const WChar) -> String {
    unsafe {
        let mut n = 0;
        while *p.add(n) != 0 {
            n += 1;
        }
        let s = std::slice::from_raw_parts(p, n);
        #[cfg(windows)]
        {
            String::from_utf16_lossy(s)
        }
        #[cfg(not(windows))]
        {
            s.iter().map(|&c| char::from_u32(c).unwrap_or('\u{fffd}')).collect()
        }
    }
}

/// `LoadSource`: normalise the path, ask the resolver, hand DXC the text as a UTF-8 blob.
/// Without a resolver (or a file) it fails, which DXC reports as "file not found" at the `#include`.
unsafe extern "system" fn handler_load_source(this: *mut c_void, filename: *const WChar, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_FAIL;
    }
    unsafe { *out = std::ptr::null_mut() };
    // Nothing may unwind into DXC: a panic (in the resolver or here) is a failed load.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { load_source(&*(this as *const IncludeHandler), filename, out) })).unwrap_or(E_FAIL)
}

unsafe fn load_source(handler: &IncludeHandler, filename: *const WChar, out: *mut *mut c_void) -> i32 {
    let Some(resolver) = handler.resolver.as_ref() else { return E_FAIL };
    if filename.is_null() {
        return E_FAIL;
    }
    let path = normalize_include_path(&unsafe { from_wide(filename) });
    let Some(text) = resolver.resolve(&path) else {
        let mut missed = handler.missed.lock().unwrap_or_else(|e| e.into_inner());
        if !missed.contains(&path) {
            missed.push(path);
        }
        return E_FAIL;
    };
    let Ok(size) = u32::try_from(text.len()) else { return E_FAIL };
    unsafe {
        let mut library = std::ptr::null_mut();
        if (handler.create)(&CLSID_DXC_LIBRARY, &IID_IDXC_LIBRARY, &mut library) < 0 || library.is_null() {
            return E_FAIL;
        }
        let library = Com(library);
        // IDxcLibrary: SetMalloc, CreateBlobFromBlob, CreateBlobFromFile,
        // CreateBlobWithEncodingFromPinned, CreateBlobWithEncodingOnHeapCopy (copies the text).
        type CreateBlob = unsafe extern "system" fn(*mut c_void, *const c_void, u32, u32, *mut *mut c_void) -> i32;
        let create_blob: CreateBlob = library.method(iunknown_slots() + 4);
        let mut blob = std::ptr::null_mut();
        if create_blob(library.0, text.as_ptr() as *const c_void, size, 65001 /* CP_UTF8 */, &mut blob) < 0 || blob.is_null() {
            return E_FAIL;
        }
        let mut loaded = handler.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if !loaded.iter().any(|(p, _)| *p == path) {
            loaded.push((path, text));
        }
        *out = blob;
    }
    S_OK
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

/// `option_args` for a compile whose `extra_args` may already name a SPIR-V target
/// (`-fspv-target-env=…`). That one wins, as it already does over the automatic Vulkan 1.2: the
/// target of `options.spirv_env` is left out, and the debug flags follow the `extra_args` target.
pub(crate) fn tail_args(options: &CompileOptions, output: DxcOutput, extra_args: &[&str], auto_env: Option<SpirvEnv>) -> Vec<String> {
    let Some(given) = extra_args.iter().find_map(|a| a.strip_prefix("-fspv-target-env")) else {
        return option_args(options, output, auto_env);
    };
    let given = given.strip_prefix('=').and_then(SpirvEnv::from_dxc_name);
    let options = CompileOptions { spirv_env: None, ..options.clone() };
    option_args(&options, output, given)
}

/// Compile HLSL with DXC. `target` is a profile such as `cs_6_0`.
pub fn compile(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str]) -> Result<Vec<u8>> {
    compile_with_options(source, entry_point, target, output, extra_args, &CompileOptions::default())
}

/// [`compile`] with [`CompileOptions`]. A `-fspv-target-env=…` in `extra_args` wins over
/// `options.spirv_env` (and over compushady's automatic Vulkan 1.2).
pub fn compile_with_options(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<Vec<u8>> {
    compile_recording(source, entry_point, target, output, extra_args, options).map(|(code, _)| code)
}

/// As [`compile_with_options`], also returning every include file DXC loaded,
/// `(normalized path, text)` (Metal ray tracing libraries keep them, see `rt_emulation`).
///
/// Answered from the shader cache when it has this compile ([`cached`]).
pub(crate) fn compile_recording(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> Result<(Vec<u8>, Vec<(String, String)>)> {
    let kind = match output {
        DxcOutput::Dxil => "dxc dxil",
        DxcOutput::Spirv => "dxc spirv",
        DxcOutput::SpirvInferredFormats => "dxc spirv inferred formats",
    };
    cached(kind, source, entry_point, target, extra_args, options, || compile_uncached(source, entry_point, target, output, extra_args, options))
}

/// [`compile_recording`] without the cache: the output, and what DXC asked the include handler
/// for (over every attempt). A ray tracing library calling `dx::MaybeReorderThread` or using
/// `dx::HitObject` gets the prelude of `reorder` or `hit_object` where DXC cannot compile them
/// itself; when only an include does, that shows once DXC has loaded the include, so a failed
/// compile is tried again with the prelude the includes need.
fn compile_uncached(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> (Result<Vec<u8>>, Asked) {
    let spirv = output != DxcOutput::Dxil;
    let Some(hint_prelude) = super::reorder::prelude(target, spirv) else {
        return compile_plain(source, entry_point, target, output, extra_args, options);
    };
    // The prelude for these texts, whether it is the hit objects', and the profile.
    let prelude_for = |texts: &[&str]| {
        if texts.iter().any(|t| super::hit_object::uses_hit_objects(t)) {
            // What the library calls, macros and includes resolved (DXC's `-P`): a query left out
            // by an `#if` must not cost it the pipelines that queries cannot have.
            let args: Vec<&str> = extra_args.iter().copied().chain(["-P"]).collect();
            let text = compile_plain(source, entry_point, target, output, &args, options).0.ok().and_then(|text| String::from_utf8(text).ok());
            let texts = text.as_deref().map_or(texts.to_vec(), |text| vec![text]);
            let (prelude, profile) = super::hit_object::prelude(target, spirv, &texts);
            (prelude, true, profile)
        } else if texts.iter().any(|t| super::reorder::uses_reorder(t)) {
            (hint_prelude.clone(), false, target.to_string())
        } else {
            (String::new(), false, target.to_string())
        }
    };
    let compile = |(prelude, hit_objects, profile): &(String, bool, String)| {
        if *hit_objects && (1..2021).contains(&options.hlsl_version) {
            let message = format!("dx::HitObject with hlsl_version {} for {target}: outside D3D12's Shader Model 6.9 it needs HLSL 2021 or later (hlsl_version 0, the DXC default, or 2021 and later)", options.hlsl_version);
            return (Err(Error::Unsupported(message)), Asked::default());
        }
        let (result, asked) = compile_plain(&format!("{prelude}{source}"), entry_point, profile, output, extra_args, options);
        (if *hit_objects { super::hit_object::finish(result, spirv) } else { result }, asked)
    };
    let first = prelude_for(&[source]);
    let (result, asked) = compile(&first);
    if result.is_ok() || asked.loaded.is_empty() {
        return (result, asked);
    }
    let texts: Vec<&str> = std::iter::once(source).chain(asked.loaded.iter().map(|(_, text)| text.as_str())).collect();
    let second = prelude_for(&texts);
    if second == first {
        return (result, asked);
    }
    let (result, mut all) = compile(&second);
    all.merge(asked);
    (result, all)
}

/// [`compile_uncached`] without the reordering prelude.
fn compile_plain(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], options: &CompileOptions) -> (Result<Vec<u8>>, Asked) {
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
    let ray_query = output != DxcOutput::Dxil && (target.starts_with("lib_") || uses_ray_queries(source));
    // Mesh and amplification shaders: below Vulkan 1.2 DXC emits SPV_NV_mesh_shader, which
    // VK_EXT_mesh_shader drivers (and SPIRV-Cross's Metal output) do not take.
    let mesh = output != DxcOutput::Dxil && (target.starts_with("ms_") || target.starts_with("as_"));
    let mut extra: Vec<&str> = extra_args.to_vec();
    // The automatic Vulkan 1.2 applies only when the caller chose no target (spec §3.2).
    let may_pick = output != DxcOutput::Dxil && options.spirv_env.is_none() && !extra.iter().any(|a| a.starts_with("-fspv-target-env"));
    let auto = (ray_query || mesh) && may_pick;
    // DXC crashes describing an opaque type (dx::HitObject's prelude has one) in the extended
    // debug info: such a source gets its text and line numbers only.
    let opaque = source.contains("SpirvOpaqueType");
    let tail_of = |extra: &[&str], auto_env| {
        let mut tail = tail_args(options, output, extra, auto_env);
        tail.retain(|a| !(opaque && a == "-fspv-debug=vulkan-with-source"));
        tail
    };
    if auto {
        extra.push("-fspv-target-env=vulkan1.2");
    }
    let tail = tail_of(&extra, auto.then_some(SpirvEnv::Vulkan1_2));
    let (result, asked) = compile_retrying(source, entry_point, target, output, &extra, &mut optional, options, &tail);
    // Ray queries only an include uses show up once DXC has loaded it: compile again for Vulkan
    // 1.2, whether the first compile failed or not (only these shaders pay a second compile).
    if may_pick && !auto && asked.loaded.iter().any(|(_, text)| uses_ray_queries(text)) {
        extra.push("-fspv-target-env=vulkan1.2");
        let tail = tail_of(&extra, Some(SpirvEnv::Vulkan1_2));
        let (result, again) = compile_retrying(source, entry_point, target, output, &extra, &mut optional, options, &tail);
        // The files of the second compile first: they are the ones its output was made from.
        let mut all = again;
        all.merge(asked);
        return (result, all);
    }
    (result, asked)
}

/// `compile` through the shader cache (`shaders::cache`). The key is every input but the
/// included files, which are only known once DXC has asked for them: the entry lists each path
/// it asked for with the SHA-256 of the text it got (or that there was none), and is a hit only
/// if `options.includes` still answers each of them the same way. Only successful compiles are
/// stored. Returns the output and the files DXC was given.
fn cached(kind: &str, source: &str, entry_point: &str, target: &str, extra_args: &[&str], options: &CompileOptions, compile: impl FnOnce() -> (Result<Vec<u8>>, Asked)) -> Result<(Vec<u8>, Vec<(String, String)>)> {
    // Naming every field: a new option must be added to the key (or ignored) here to compile.
    let CompileOptions { defines, includes, name, hlsl_version, enable_16bit_types, optimization, debug_info, warnings_as_errors, row_major, spirv_env } = options;
    let key = cache::key(kind, |k| {
        k.str(identity().unwrap_or("no dxc")).str(source).str(entry_point).str(target).strs(extra_args);
        k.u32(defines.len() as u32);
        for (name, value) in defines {
            k.str(name).str(value);
        }
        k.u32(name.is_some() as u32).str(name.as_deref().unwrap_or(""));
        k.u32(*hlsl_version).u32(*enable_16bit_types as u32).u32(*optimization as u32).u32(*debug_info as u32).u32(*warnings_as_errors as u32).u32(*row_major as u32);
        k.str(spirv_env.map_or("", SpirvEnv::dxc_name));
    });
    // A resolver that panics has no file, as in the include handler.
    let resolve = |path: &str| includes.as_ref().and_then(|r| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.resolve(path))).ok().flatten());
    let hit = cache::fetch(&key, |payload| {
        let mut entry = cache::Reader(payload);
        let mut loaded = Vec::new();
        for _ in 0..entry.u32()? {
            let path = entry.str()?;
            let digest = entry.bytes()?;
            match resolve(path) {
                Some(text) if digest == cache::digest(text.as_bytes()) => loaded.push((path.to_string(), text)),
                None if digest.is_empty() => {}
                _ => return None,
            }
        }
        let code = entry.bytes()?.to_vec();
        entry.end()?;
        Some((code, loaded))
    });
    if let Some(hit) = hit {
        return Ok(hit);
    }
    let (result, asked) = compile();
    let code = result?;
    if key.is_some() {
        let mut entry = cache::Writer::default().u32((asked.loaded.len() + asked.missed.len()) as u32);
        for (path, text) in &asked.loaded {
            entry = entry.str(path).bytes(&cache::digest(text.as_bytes()));
        }
        for path in &asked.missed {
            entry = entry.str(path).bytes(&[]);
        }
        cache::store(&key, &entry.bytes(&code).finish());
    }
    Ok((code, asked.loaded))
}

/// The DXC build compushady compiles with, for the shader cache's keys: its version and commit
/// (`IDxcVersionInfo2`), the size of its library and of the validator's beside it. `None` when
/// no DXC loads.
pub(crate) fn identity() -> Option<&'static str> {
    static IDENTITY: OnceLock<Option<String>> = OnceLock::new();
    IDENTITY
        .get_or_init(|| {
            let dxc = load().ok()?;
            let size = |path: &std::path::Path| std::fs::metadata(path).map_or(0, |m| m.len());
            let (_, dxil) = lib_names();
            let validator = dxc.path.parent().map_or(0, |dir| size(&dir.join(dxil)));
            let mut identity = format!("dxc {} bytes, validator {} ({validator} bytes)", size(&dxc.path), dxc.validator_create.is_some());
            unsafe {
                let mut info = std::ptr::null_mut();
                let two = (dxc.create)(&CLSID_DXC_COMPILER, &IID_IDXC_VERSION_INFO2, &mut info) >= 0 && !info.is_null();
                if !two && ((dxc.create)(&CLSID_DXC_COMPILER, &IID_IDXC_VERSION_INFO, &mut info) < 0 || info.is_null()) {
                    return Some(identity);
                }
                let info = Com(info);
                // IDxcVersionInfo: GetVersion, GetFlags; IDxcVersionInfo2: GetCommitInfo
                let get_version: unsafe extern "system" fn(*mut c_void, *mut u32, *mut u32) -> i32 = info.method(iunknown_slots());
                let (mut major, mut minor) = (0, 0);
                if get_version(info.0, &mut major, &mut minor) >= 0 {
                    identity.push_str(&format!(", version {major}.{minor}"));
                }
                if two {
                    let get_commit: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut std::ffi::c_char) -> i32 = info.method(iunknown_slots() + 2);
                    let (mut count, mut hash) = (0, std::ptr::null_mut());
                    // The hash is a few bytes DXC allocated, read once per process: not freed.
                    if get_commit(info.0, &mut count, &mut hash) >= 0 && !hash.is_null() {
                        identity.push_str(&format!(", commit {count} {}", std::ffi::CStr::from_ptr(hash).to_string_lossy()));
                    }
                }
            }
            Some(identity)
        })
        .as_deref()
}



/// The text of `source` after DXC's preprocessor (`-P`), with the same defines, includes and
/// SPIR-V predefines as a SPIR-V compile for `target`: includes are inlined and macros
/// expanded, comments are gone.
pub(crate) fn preprocess(source: &str, entry_point: &str, target: &str, options: &CompileOptions) -> Result<String> {
    // Debug info and -WX change nothing the preprocessor writes.
    let options = CompileOptions { debug_info: false, warnings_as_errors: false, ..options.clone() };
    let (text, _) = cached("dxc preprocess", source, entry_point, target, &[], &options, || {
        let tail = tail_args(&options, DxcOutput::Spirv, &[], None);
        compile_retrying(source, entry_point, target, DxcOutput::Spirv, &["-P"], &mut Vec::new(), &options, &tail)
    })?;
    Ok(String::from_utf8_lossy(&text).trim_end_matches('\0').to_string())
}

/// HLSL text using inline ray tracing, which needs SPIR-V 1.4+ (Vulkan 1.2).
fn uses_ray_queries(text: &str) -> bool {
    text.contains("RayQuery") || text.contains("RaytracingAccelerationStructure")
}

/// One compile, each attempt with its own include handler, retried without the `optional`
/// flags an older DXC reports as unknown. Also returns what the last attempt asked the include
/// handler for, whether it succeeded or not.
#[allow(clippy::too_many_arguments)]
fn compile_retrying(source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], optional: &mut Vec<&[&str]>, options: &CompileOptions, tail: &[String]) -> (Result<Vec<u8>>, Asked) {
    let dxc = match load() {
        Ok(dxc) => dxc,
        Err(e) => return (Err(e), Asked::default()),
    };
    loop {
        let flags: Vec<&str> = optional.iter().flat_map(|f| f.iter().copied()).collect();
        let handler = OwnedHandler::new(dxc.create, options.includes.clone());
        let result = compile_with(dxc, &handler, source, entry_point, target, output, extra_args, &flags, tail, options.name.is_some());
        let loaded = handler.take_asked();
        match result {
            Err(Error::Shader { message, diagnostics }) if message.starts_with("Unknown argument") => {
                let before = optional.len();
                optional.retain(|f| !message.contains(f[0]));
                if optional.len() == before {
                    return (Err(Error::Shader { message, diagnostics }), loaded);
                }
            }
            other => return (other, loaded),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_with(dxc: &Dxc, handler: &OwnedHandler, source: &str, entry_point: &str, target: &str, output: DxcOutput, extra_args: &[&str], optional: &[&str], tail: &[String], named: bool) -> Result<Vec<u8>> {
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
        let hr = compile(compiler.0, &buffer, arg_ptrs.as_ptr(), arg_ptrs.len() as u32, handler.as_com(), &IID_IDXC_RESULT, &mut result);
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
            let diagnostics = parse_clang(&message, &|f| dxc_file(f, named));
            return Err(shader_error(message, diagnostics));
        }
        let mut blob = std::ptr::null_mut();
        get_result(result.0, &mut blob);
        if blob.is_null() {
            return Err(Error::Compiler("DXC returned no output".into()));
        }
        let blob = Com(blob);
        if extra_args.contains(&"-P") {
            // Preprocessed text, not a shader.
            return Ok(blob_bytes(&blob));
        }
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

/// A resource a DXIL shader reads, from DXC's reflection of it: `name` as written in the source
/// (a cbuffer by its own name), bound at `register` (and the `count - 1` after it) of `class`
/// in register space `space`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DxilResource {
    pub name: String,
    pub class: crate::BindingClass,
    pub register: u32,
    pub count: u32,
    pub space: u32,
}

const IID_IDXC_UTILS: Guid = Guid(0x4605c4cb, 0x2019, 0x492a, [0xad, 0xa4, 0x65, 0xf2, 0x0b, 0xb7, 0xd6, 0x7f]);
const IID_ID3D12_SHADER_REFLECTION: Guid = Guid(0x5a58797d, 0xa72c, 0x478d, [0x8b, 0xa2, 0xef, 0xc6, 0xb0, 0xef, 0xe8, 0x8e]);

/// D3D12_SHADER_INPUT_BIND_DESC.
#[repr(C)]
struct InputBindDesc {
    name: *const std::ffi::c_char,
    kind: u32,
    bind_point: u32,
    bind_count: u32,
    flags: u32,
    return_type: u32,
    dimension: u32,
    samples: u32,
    space: u32,
    id: u32,
}

/// The resources a DXIL shader (not a library) reads, with their registers, from DXC's
/// reflection of its container (IDxcUtils::CreateReflection).
pub(crate) fn dxil_resources(code: &[u8]) -> Result<Vec<DxilResource>> {
    dxil_reflection(code).map(|(resources, _)| resources)
}

/// [`dxil_resources`] with the thread-group size (zeros for stages without one).
pub(crate) fn dxil_reflection(code: &[u8]) -> Result<(Vec<DxilResource>, [u32; 3])> {
    let dxc = load()?;
    unsafe {
        let mut utils = std::ptr::null_mut();
        let hr = (dxc.create)(&CLSID_DXC_LIBRARY, &IID_IDXC_UTILS, &mut utils);
        if hr < 0 || utils.is_null() {
            return Err(Error::Compiler(format!("unable to create IDxcUtils ({hr:#x})")));
        }
        let utils = Com(utils);
        // IDxcUtils::CreateReflection
        type CreateReflection = unsafe extern "system" fn(*mut c_void, *const DxcBuffer, *const Guid, *mut *mut c_void) -> i32;
        let create_reflection: CreateReflection = utils.method(iunknown_slots() + 10);
        let buffer = DxcBuffer { ptr: code.as_ptr() as *const c_void, size: code.len(), encoding: 0 };
        let mut reflection = std::ptr::null_mut();
        let hr = create_reflection(utils.0, &buffer, &IID_ID3D12_SHADER_REFLECTION, &mut reflection);
        if hr < 0 || reflection.is_null() {
            return Err(Error::Compiler(format!("unable to reflect the DXIL shader ({hr:#x})")));
        }
        let reflection = Com(reflection);
        // ID3D12ShaderReflection::GetResourceBindingDesc fails past the last resource.
        type GetResourceBindingDesc = unsafe extern "system" fn(*mut c_void, u32, *mut InputBindDesc) -> i32;
        let get: GetResourceBindingDesc = reflection.method(iunknown_slots() + 3);
        let mut out = Vec::new();
        for i in 0.. {
            let mut desc: InputBindDesc = std::mem::zeroed();
            if get(reflection.0, i, &mut desc) < 0 {
                break;
            }
            use crate::BindingClass::*;
            let class = match desc.kind {
                0 => Cbv,
                1 | 2 | 5 | 7 | 12 => Srv,
                3 => Sampler,
                4 | 6 | 8..=11 | 13 => Uav,
                _ => continue,
            };
            let name = if desc.name.is_null() { String::new() } else { std::ffi::CStr::from_ptr(desc.name).to_string_lossy().into_owned() };
            out.push(DxilResource { name, class, register: desc.bind_point, count: desc.bind_count, space: desc.space });
        }
        // ID3D12ShaderReflection::GetThreadGroupSize
        type GetThreadGroupSize = unsafe extern "system" fn(*mut c_void, *mut u32, *mut u32, *mut u32) -> u32;
        let threads: GetThreadGroupSize = reflection.method(iunknown_slots() + 17);
        let mut size = [0u32; 3];
        let [x, y, z] = &mut size;
        threads(reflection.0, x, y, z);
        Ok((out, size))
    }
}

/// A type in a DXIL constant buffer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CbType {
    /// `vectors` vectors of `components` scalars of `size` bytes: a scalar, a vector, or a
    /// matrix as it is stored (its columns, or its rows when it is row-major).
    Numeric { vectors: u32, components: u32, size: u32 },
    /// The members with their offsets in the struct, as HLSL placed them.
    Struct(Vec<(u32, CbType)>),
    Array(u32, Box<CbType>),
}

impl CbType {
    /// Bytes in an HLSL constant buffer: a vector of a matrix and an element of an array each
    /// start a 16-byte row.
    fn hlsl_size(&self) -> u32 {
        match self {
            CbType::Numeric { vectors, components, size } => (vectors - 1) * 16 + components * size,
            CbType::Struct(members) => members.iter().map(|(offset, ty)| offset + ty.hlsl_size()).max().unwrap_or(0),
            CbType::Array(count, element) => count.saturating_sub(1) * element.hlsl_size().next_multiple_of(16) + element.hlsl_size(),
        }
    }

    /// Alignment in the scalar layout compushady's SPIR-V uses (`-fvk-use-scalar-layout`):
    /// that of the widest scalar inside.
    fn packed_align(&self) -> u32 {
        match self {
            CbType::Numeric { size, .. } => *size,
            CbType::Struct(members) => members.iter().map(|(_, ty)| ty.packed_align()).max().unwrap_or(4),
            CbType::Array(_, element) => element.packed_align(),
        }
    }

    fn packed_size(&self) -> u32 {
        match self {
            CbType::Numeric { vectors, components, size } => vectors * components * size,
            CbType::Struct(members) => members.iter().fold(0u32, |at, (_, ty)| at.next_multiple_of(ty.packed_align()) + ty.packed_size()).next_multiple_of(self.packed_align()),
            CbType::Array(count, element) => count * element.packed_size().next_multiple_of(element.packed_align()),
        }
    }

    /// `(packed, hlsl)` for every 4-byte word of the type at those two offsets (in words).
    fn words(&self, packed: u32, hlsl: u32, out: &mut Vec<(u32, u32)>) {
        match self {
            CbType::Numeric { vectors, components, size } => {
                for v in 0..*vectors {
                    for w in 0..components * size / 4 {
                        out.push(((packed + v * components * size) / 4 + w, (hlsl + v * 16) / 4 + w));
                    }
                }
            }
            CbType::Struct(members) => {
                let mut at = packed;
                for (offset, ty) in members {
                    at = at.next_multiple_of(ty.packed_align());
                    ty.words(at, hlsl + offset, out);
                    at += ty.packed_size();
                }
            }
            CbType::Array(count, element) => {
                let (packed_stride, hlsl_stride) = (element.packed_size().next_multiple_of(element.packed_align()), element.hlsl_size().next_multiple_of(16));
                for i in 0..*count {
                    element.words(packed + i * packed_stride, hlsl + i * hlsl_stride, out);
                }
            }
        }
    }

    /// Where HLSL reads each 4-byte word of the block that Vulkan (and every SPIR-V backend)
    /// reads packed: `(word of the packed block, word of the HLSL constant buffer)`, in order.
    /// `None` for what has no such pairing (vectors of 8-byte scalars, which HLSL splits).
    pub(crate) fn push_words(&self) -> Option<Vec<(u32, u32)>> {
        fn splits(ty: &CbType) -> bool {
            match ty {
                CbType::Numeric { components, size, .. } => *size != 4 && (*size != 8 || *components > 1),
                CbType::Struct(members) => members.iter().any(|(_, ty)| splits(ty)),
                CbType::Array(_, element) => splits(element),
            }
        }
        if splits(self) {
            return None;
        }
        let mut out = Vec::new();
        self.words(0, 0, &mut out);
        Some(out)
    }
}

/// D3D12_SHADER_TYPE_DESC.
#[repr(C)]
struct TypeDesc {
    class: u32,
    kind: u32,
    rows: u32,
    columns: u32,
    elements: u32,
    members: u32,
    offset: u32,
    name: *const std::ffi::c_char,
}

/// D3D12_SHADER_VARIABLE_DESC.
#[repr(C)]
struct VariableDesc {
    name: *const std::ffi::c_char,
    start_offset: u32,
    size: u32,
    flags: u32,
    default_value: *const c_void,
    start_texture: u32,
    texture_size: u32,
    start_sampler: u32,
    sampler_size: u32,
}

/// D3D12_SHADER_BUFFER_DESC.
#[repr(C)]
struct BufferDesc {
    name: *const std::ffi::c_char,
    kind: u32,
    variables: u32,
    size: u32,
    flags: u32,
}

/// The method at `index` of a reflection object (these are not COM objects: no IUnknown).
unsafe fn plain_method<F: Copy>(object: *mut c_void, index: usize) -> F {
    unsafe {
        let vtable = *(object as *const *const usize);
        std::mem::transmute_copy(&*vtable.add(index))
    }
}

/// An ID3D12ShaderReflectionType and its offset in its parent; `None` for types compushady
/// has no layout for (objects, 16-bit scalars).
unsafe fn cb_type(ty: *mut c_void, depth: u32) -> Option<(u32, CbType)> {
    unsafe {
        type GetDesc = unsafe extern "system" fn(*mut c_void, *mut TypeDesc) -> i32;
        type GetMember = unsafe extern "system" fn(*mut c_void, u32) -> *mut c_void;
        let mut desc: TypeDesc = std::mem::zeroed();
        if ty.is_null() || depth > 16 || plain_method::<GetDesc>(ty, 0)(ty, &mut desc) < 0 {
            return None;
        }
        // D3D_SHADER_VARIABLE_TYPE: bool, int, float, uint are 4 bytes in a constant buffer
        // double is 8.
        let size = || match desc.kind {
            1 | 2 | 3 | 19 => Some(4),
            39 => Some(8),
            _ => None,
        };
        // D3D_SHADER_VARIABLE_CLASS
        let base = match desc.class {
            0 => CbType::Numeric { vectors: 1, components: 1, size: size()? },
            1 => CbType::Numeric { vectors: 1, components: desc.columns, size: size()? },
            2 => CbType::Numeric { vectors: desc.rows, components: desc.columns, size: size()? },
            3 => CbType::Numeric { vectors: desc.columns, components: desc.rows, size: size()? },
            5 => {
                let member: GetMember = plain_method(ty, 1);
                CbType::Struct((0..desc.members).map(|i| cb_type(member(ty, i), depth + 1)).collect::<Option<_>>()?)
            }
            _ => return None,
        };
        Some((desc.offset, if desc.elements > 0 { CbType::Array(desc.elements, Box::new(base)) } else { base }))
    }
}

/// The constant buffer a DXIL shader (not a library) reads at `b<register>` of space 0, as a
/// struct of its variables. `None` when it reads none there, or one compushady cannot lay out.
pub(crate) fn dxil_cbuffer(code: &[u8], register: u32) -> Result<Option<CbType>> {
    let dxc = load()?;
    unsafe {
        let mut utils = std::ptr::null_mut();
        let hr = (dxc.create)(&CLSID_DXC_LIBRARY, &IID_IDXC_UTILS, &mut utils);
        if hr < 0 || utils.is_null() {
            return Err(Error::Compiler(format!("unable to create IDxcUtils ({hr:#x})")));
        }
        let utils = Com(utils);
        type CreateReflection = unsafe extern "system" fn(*mut c_void, *const DxcBuffer, *const Guid, *mut *mut c_void) -> i32;
        let create_reflection: CreateReflection = utils.method(iunknown_slots() + 10);
        let buffer = DxcBuffer { ptr: code.as_ptr() as *const c_void, size: code.len(), encoding: 0 };
        let mut reflection = std::ptr::null_mut();
        let hr = create_reflection(utils.0, &buffer, &IID_ID3D12_SHADER_REFLECTION, &mut reflection);
        if hr < 0 || reflection.is_null() {
            return Err(Error::Compiler(format!("unable to reflect the DXIL shader ({hr:#x})")));
        }
        let reflection = Com(reflection);
        type GetResourceBindingDesc = unsafe extern "system" fn(*mut c_void, u32, *mut InputBindDesc) -> i32;
        let get: GetResourceBindingDesc = reflection.method(iunknown_slots() + 3);
        let mut name = std::ptr::null();
        for i in 0.. {
            let mut desc: InputBindDesc = std::mem::zeroed();
            if get(reflection.0, i, &mut desc) < 0 {
                break;
            }
            if desc.kind == 0 && desc.space == 0 && desc.bind_point == register {
                name = desc.name;
                break;
            }
        }
        if name.is_null() {
            return Ok(None);
        }
        // ID3D12ShaderReflection::GetConstantBufferByName, then the buffer's variables
        type ByName = unsafe extern "system" fn(*mut c_void, *const std::ffi::c_char) -> *mut c_void;
        type GetBufferDesc = unsafe extern "system" fn(*mut c_void, *mut BufferDesc) -> i32;
        type GetVariable = unsafe extern "system" fn(*mut c_void, u32) -> *mut c_void;
        type GetVariableDesc = unsafe extern "system" fn(*mut c_void, *mut VariableDesc) -> i32;
        type GetType = unsafe extern "system" fn(*mut c_void) -> *mut c_void;
        let by_name: ByName = reflection.method(iunknown_slots() + 2);
        let cb = by_name(reflection.0, name);
        let mut desc: BufferDesc = std::mem::zeroed();
        if cb.is_null() || plain_method::<GetBufferDesc>(cb, 0)(cb, &mut desc) < 0 {
            return Ok(None);
        }
        let mut members = Vec::new();
        for i in 0..desc.variables {
            let variable = plain_method::<GetVariable>(cb, 1)(cb, i);
            let mut v: VariableDesc = std::mem::zeroed();
            if variable.is_null() || plain_method::<GetVariableDesc>(variable, 0)(variable, &mut v) < 0 {
                return Ok(None);
            }
            let Some((_, ty)) = cb_type(plain_method::<GetType>(variable, 1)(variable), 0) else { return Ok(None) };
            members.push((v.start_offset, ty));
        }
        Ok(Some(CbType::Struct(members)))
    }
}

/// True when a DXC library can be loaded.
pub fn available() -> bool {
    load().is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_words_follow_both_layouts() {
        let scalar = CbType::Numeric { vectors: 1, components: 1, size: 4 };
        let vector = |n| CbType::Numeric { vectors: 1, components: n, size: 4 };
        // uint a; uint values[3]: HLSL starts the array, and each element, on a row
        let block = CbType::Struct(vec![(0, scalar.clone()), (16, CbType::Array(3, Box::new(scalar.clone())))]);
        assert_eq!(block.push_words().unwrap(), [(0, 0), (1, 4), (2, 8), (3, 12)]);
        // uint a; float3x3 m (columns): 12-byte columns packed, 16-byte rows in HLSL
        let block = CbType::Struct(vec![(0, scalar.clone()), (16, CbType::Numeric { vectors: 3, components: 3, size: 4 })]);
        assert_eq!(block.push_words().unwrap(), [(0, 0), (1, 4), (2, 5), (3, 6), (4, 8), (5, 9), (6, 10), (7, 12), (8, 13), (9, 14)]);
        // uint a; double d; uint b: the double is aligned to 8 in both
        let block = CbType::Struct(vec![(0, scalar.clone()), (8, CbType::Numeric { vectors: 1, components: 1, size: 8 }), (16, scalar.clone())]);
        assert_eq!(block.push_words().unwrap(), [(0, 0), (2, 2), (3, 3), (4, 4)]);
        // struct { uint x; uint3 y; } pairs[2] after a uint2: elements 16 bytes apart in both
        let pair = CbType::Struct(vec![(0, scalar.clone()), (4, vector(3))]);
        let block = CbType::Struct(vec![(0, vector(2)), (16, CbType::Array(2, Box::new(pair)))]);
        assert_eq!(block.push_words().unwrap(), [(0, 0), (1, 1), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8), (7, 9), (8, 10), (9, 11)]);
        // vectors of doubles are split by HLSL: no pairing
        assert!(CbType::Numeric { vectors: 1, components: 3, size: 8 }.push_words().is_none());
    }

    #[test]
    fn dxil_cbuffer_reads_the_hlsl_layout() {
        let source = "struct Push { uint a; uint values[2]; float2x3 m; };
ConstantBuffer<Push> push : register(b0);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(1,1,1)] void main() { o[0] = push.a + push.values[1] + uint(push.m[1][2]); }";
        let dxil = compile(source, "main", "cs_6_0", DxcOutput::Dxil, &[]).unwrap();
        let scalar = CbType::Numeric { vectors: 1, components: 1, size: 4 };
        let block = dxil_cbuffer(&dxil, 0).unwrap().unwrap();
        // one variable, the struct: a at 0, the array at 16, the matrix (3 columns of 2) at 48
        let push = CbType::Struct(vec![(0, scalar.clone()), (16, CbType::Array(2, Box::new(scalar))), (48, CbType::Numeric { vectors: 3, components: 2, size: 4 })]);
        assert_eq!(block, CbType::Struct(vec![(0, push)]));
        assert!(dxil_cbuffer(&dxil, 1).unwrap().is_none());
    }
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

    // A target in `extra_args` wins over `options.spirv_env`, and the debug flags follow it.
    #[test]
    fn extra_args_target_wins() {
        let o = CompileOptions::default().debug_info().spirv_env(SpirvEnv::Vulkan1_1);
        assert_eq!(tail_args(&o, DxcOutput::Spirv, &[], None), ["-fspv-target-env=vulkan1.1", "-Zi"]);
        assert_eq!(tail_args(&o, DxcOutput::Spirv, &["-fspv-target-env=vulkan1.2"], None), ["-Zi", "-fspv-debug=vulkan-with-source"]);
        let o = CompileOptions::default().debug_info().spirv_env(SpirvEnv::Vulkan1_3);
        assert_eq!(tail_args(&o, DxcOutput::Spirv, &["-O1", "-fspv-target-env=vulkan1.1"], None), ["-Zi"]);
        // A target compushady doesn't know (universal1.5, vulkan1.4): no extended debug info.
        assert_eq!(tail_args(&o, DxcOutput::Spirv, &["-fspv-target-env=universal1.5"], None), ["-Zi"]);
        // Without a target in `extra_args`, the same as `option_args`.
        assert_eq!(tail_args(&o, DxcOutput::Spirv, &["-O1"], None), option_args(&o, DxcOutput::Spirv, None));
    }

    #[test]
    fn optimization_levels() {
        for (level, flag) in [(Optimization::O0, Some("-O0")), (Optimization::O1, Some("-O1")), (Optimization::O2, Some("-O2")), (Optimization::O3, None)] {
            let args = option_args(&CompileOptions::default().optimization(level), DxcOutput::Dxil, None);
            assert_eq!(args.first().map(String::as_str), flag);
        }
    }

    const INCLUDING_TWICE: &str = "#include \"./lib/a.hlsl\"\n#include \"lib\\a.hlsl\"\nRWStructuredBuffer<uint> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0] = A(); }\n";

    /// `compile_recording` returns each loaded include once, by its normalized path.
    #[test]
    fn records_loaded_includes() {
        if !available() {
            println!("skipped: no dxc");
            return;
        }
        let lib = "#ifndef A_HLSL\n#define A_HLSL\nuint A() { return 2; }\n#endif\n";
        let options = CompileOptions::default().includes(crate::shaders::IncludeMap::new([("lib/a.hlsl", lib)]));
        // DXIL only where D3D12 is (the tests' binary types): it needs the validator to sign it.
        let outputs: &[DxcOutput] = if cfg!(windows) { &[DxcOutput::Spirv, DxcOutput::Dxil] } else { &[DxcOutput::Spirv] };
        for &output in outputs {
            let (code, loaded) = compile_recording(INCLUDING_TWICE, "main", "cs_6_0", output, &[], &options).unwrap();
            assert!(!code.is_empty());
            assert_eq!(loaded, [("lib/a.hlsl".to_string(), lib.to_string())], "{output:?}");
        }
        // Without includes nothing is recorded.
        let (_, loaded) = compile_recording("[numthreads(1, 1, 1)] void main() {}", "main", "cs_6_0", DxcOutput::Spirv, &[], &CompileOptions::default()).unwrap();
        assert!(loaded.is_empty());
    }

    /// Counts the resolver calls, per path.
    struct Counting(crate::shaders::IncludeMap, std::sync::Mutex<Vec<String>>);

    impl IncludeResolver for Counting {
        fn resolve(&self, path: &str) -> Option<String> {
            self.1.lock().unwrap().push(path.to_string());
            self.0.resolve(path)
        }
    }

    /// DXC asks for the same file under two spellings twice (so the include handler's duplicate
    /// check is needed): it is recorded once. Compiled without the shader cache, whose hits ask
    /// the resolver for each recorded file only once.
    #[test]
    fn two_spellings_are_recorded_once() {
        if !available() {
            println!("skipped: no dxc");
            return;
        }
        let lib = "#ifndef A_HLSL\n#define A_HLSL\nuint A() { return 2; }\n#endif\n";
        let counting = std::sync::Arc::new(Counting(crate::shaders::IncludeMap::new([("lib/a.hlsl", lib)]), Default::default()));
        let options = CompileOptions { includes: Some(counting.clone()), ..Default::default() };
        let (code, asked) = compile_uncached(INCLUDING_TWICE, "main", "cs_6_0", DxcOutput::Spirv, &[], &options);
        code.unwrap();
        // DXC doesn't merge "./lib/a.hlsl" and "lib\a.hlsl": the handler sees both loads.
        assert_eq!(*counting.1.lock().unwrap(), ["lib/a.hlsl", "lib/a.hlsl"]);
        assert_eq!(asked.loaded, [("lib/a.hlsl".to_string(), lib.to_string())]);
    }

    struct Panicking;

    impl IncludeResolver for Panicking {
        fn resolve(&self, _path: &str) -> Option<String> {
            panic!("a resolver panicking on purpose (test)")
        }
    }

    /// A panicking resolver is a failed load: DXC reports the include as not found.
    #[test]
    fn panicking_resolver_is_a_missing_file() {
        if !available() {
            println!("skipped: no dxc");
            return;
        }
        let options = CompileOptions::default().includes(Panicking);
        match compile_with_options(INCLUDING_TWICE, "main", "cs_6_0", DxcOutput::Spirv, &[], &options) {
            Err(Error::Shader { message, diagnostics }) => {
                assert_eq!((diagnostics[0].file.as_deref(), diagnostics[0].line), (Some(SOURCE_NAME), 1), "{message}");
                // The missing file is the include the resolver failed on.
                assert!(diagnostics[0].message.contains("lib/a.hlsl"), "{message}");
            }
            other => panic!("expected Error::Shader, got {:?}", other.map(|c| c.len())),
        }
    }

    /// DXC releases every reference it takes on the include handler before `Compile` returns,
    /// on success and on failure, so no handler is ever leaked. Compiled without the shader
    /// cache, whose hits never reach DXC.
    #[test]
    fn include_handler_is_released() {
        if !available() {
            println!("skipped: no dxc");
            return;
        }
        let lib = "#ifndef A_HLSL\n#define A_HLSL\nuint A() { return 2; }\n#endif\n";
        let options = CompileOptions::default().includes(crate::shaders::IncludeMap::new([("lib/a.hlsl", lib)]));
        let outputs: &[DxcOutput] = if cfg!(windows) { &[DxcOutput::Spirv, DxcOutput::Dxil] } else { &[DxcOutput::Spirv] };
        for &output in outputs {
            compile_uncached(INCLUDING_TWICE, "main", "cs_6_0", output, &[], &options).0.unwrap();
            assert!(compile_uncached("#include \"missing.hlsl\"\n", "main", "cs_6_0", output, &[], &options).0.is_err());
            compile_uncached("[numthreads(1, 1, 1)] void main() {}", "main", "cs_6_0", output, &[], &CompileOptions::default()).0.unwrap();
        }
        assert_eq!(LEAKED_HANDLERS.load(Ordering::SeqCst), 0);
    }

    // DXIL numbers the registers over what the shader reads, SPIR-V over what it declares.
    #[test]
    fn dxil_registers_count_what_the_shader_reads() {
        if !available() {
            return;
        }
        let source = "StructuredBuffer<uint> a; StructuredBuffer<uint> b; Texture2D<float> c : register(t1); RWStructuredBuffer<uint> o; [numthreads(1, 1, 1)] void main() { o[0] = b[0] + c.Load(0); }";
        let dxil = compile(source, "main", "cs_6_0", DxcOutput::Dxil, &[]).unwrap();
        let mut r: Vec<_> = dxil_resources(&dxil).unwrap().into_iter().map(|r| (r.name, r.class, r.register, r.count)).collect();
        r.sort_by(|a, b| a.0.cmp(&b.0));
        use crate::BindingClass::*;
        assert_eq!(r, [("b".into(), Srv, 0, 1), ("c".into(), Srv, 1, 1), ("o".into(), Uav, 0, 1)]);
        let spirv = crate::shaders::reflect_spirv(&compile(source, "main", "cs_6_0", DxcOutput::Spirv, &[]).unwrap()).unwrap();
        assert_eq!(spirv.get("b").map(|b| b.slot), Some(2));
        assert_eq!(spirv.get("c").map(|b| b.slot), Some(1));
    }
}
