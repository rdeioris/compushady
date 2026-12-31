//! C ABI of compushady.
//!
//! The Python module drives this library through `ctypes`, which keeps one binary working on
//! every CPython from 3.6 on (and releases the GIL around every call). C/C++ hosts can use it too.
//!
//! Conventions:
//! - Objects are opaque pointers created by `compushady_*_create*`/`compushady_compile_*` and released with the
//!   matching `compushady_*_free`. Resources keep what they need alive internally.
//! - Every fallible function returns a status (`COMPUSHADY_OK` = 0, otherwise one of the
//!   `COMPUSHADY_ERROR_*` codes); the message is available from `compushady_last_error()` on the
//!   same thread.
//! - HLSL compile options (defines, includes, the source's name, DXC flags) are passed to
//!   `compushady_compile_hlsl_with()` and `compushady_reflect_hlsl_with()` as a
//!   `CompushadyCompileOptions` (NULL or a zeroed struct: the plain compile).
//! - Shader compile failures return `COMPUSHADY_ERROR_SHADER` (12); their diagnostics are read with
//!   `compushady_last_diagnostic_count()` and `compushady_last_diagnostic()`.
//! - `COMPUSHADY_ERROR_DEVICE_LOST` (13) means the device was lost; every later fallible call on it
//!   or its objects returns it too. `compushady_last_device_lost_report()` gives the reason and,
//!   with breadcrumbs on (`compushady_set_breadcrumbs()` before the device is discovered), what
//!   the GPU was doing.
//! - Strings are UTF-8, NUL terminated.

#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

use compushady as cs;
use compushady::shaders::IncludeResolver;
use compushady::{BackendKind, BackendOptions};

mod dlpack;
#[cfg(feature = "html")]
mod html;
#[cfg(feature = "onnx")]
mod onnx;
mod utils;
#[cfg(any(windows, target_os = "macos", all(target_os = "linux", feature = "gamepad")))]
mod utils_gamepad;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod utils_hid;

pub const COMPUSHADY_OK: i32 = 0;
pub const COMPUSHADY_ERROR_BUFFER: i32 = 1;
pub const COMPUSHADY_ERROR_TEXTURE1D: i32 = 2;
pub const COMPUSHADY_ERROR_TEXTURE2D: i32 = 3;
pub const COMPUSHADY_ERROR_TEXTURE3D: i32 = 4;
pub const COMPUSHADY_ERROR_SAMPLER: i32 = 5;
pub const COMPUSHADY_ERROR_HEAP: i32 = 6;
pub const COMPUSHADY_ERROR_VALUE: i32 = 7;
pub const COMPUSHADY_ERROR_UNSUPPORTED: i32 = 8;
pub const COMPUSHADY_ERROR_BACKEND: i32 = 9;
pub const COMPUSHADY_ERROR_UNKNOWN_BACKEND: i32 = 10;
pub const COMPUSHADY_ERROR_COMPILER: i32 = 11;
pub const COMPUSHADY_ERROR_SHADER: i32 = 12;
pub const COMPUSHADY_ERROR_DEVICE_LOST: i32 = 13;
pub const COMPUSHADY_ERROR_IO: i32 = 14;

pub const COMPUSHADY_SEVERITY_ERROR: u32 = 0;
pub const COMPUSHADY_SEVERITY_WARNING: u32 = 1;
pub const COMPUSHADY_SEVERITY_NOTE: u32 = 2;

struct StoredDiagnostic {
    file: Option<CString>,
    line: u32,
    column: u32,
    severity: u32,
    message: CString,
}

/// The last device loss on this thread, as C strings (the pointers in `CompushadyDeviceLostReport`
/// point into it).
struct StoredLost {
    reason: CString,
    report: Option<StoredReport>,
}

struct StoredReport {
    list: CString,
    // Owners of the strings the `*_ptrs` vectors point at.
    _open_groups: Vec<CString>,
    open_group_ptrs: Vec<*const c_char>,
    last_completed: Option<CString>,
    fault_address: Option<u64>,
    _fault_resources: Vec<CString>,
    fault_resource_ptrs: Vec<*const c_char>,
    details: CString,
    submission: u64,
    queue: u32,
}

impl StoredReport {
    fn new(r: &cs::DeviceLostReport) -> StoredReport {
        let open_groups: Vec<CString> = r.open_groups.iter().map(|g| c_string(g)).collect();
        let fault_resources: Vec<CString> = r.fault_resources.iter().map(|g| c_string(g)).collect();
        // The CString heap buffers do not move when the vectors do.
        StoredReport {
            list: c_string(&r.list),
            open_group_ptrs: open_groups.iter().map(|c| c.as_ptr()).collect(),
            _open_groups: open_groups,
            last_completed: r.last_completed.as_deref().map(c_string),
            fault_address: r.fault_address,
            fault_resource_ptrs: fault_resources.iter().map(|c| c.as_ptr()).collect(),
            _fault_resources: fault_resources,
            details: c_string(&r.details),
            submission: r.submission,
            queue: r.queue as u32,
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static LAST_LOST: RefCell<Option<StoredLost>> = const { RefCell::new(None) };
    static LAST_DIAGNOSTICS: RefCell<Vec<StoredDiagnostic>> = const { RefCell::new(Vec::new()) };
}

fn c_string(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap_or_default()
}

fn set_error(code: i32, msg: String) -> i32 {
    let msg = c_string(&msg);
    LAST_ERROR.with(|e| *e.borrow_mut() = msg);
    LAST_DIAGNOSTICS.with(|d| d.borrow_mut().clear());
    LAST_LOST.with(|l| *l.borrow_mut() = None);
    code
}

fn fail(e: cs::Error) -> i32 {
    let code = match &e {
        cs::Error::Buffer(_) => COMPUSHADY_ERROR_BUFFER,
        cs::Error::Texture1D(_) => COMPUSHADY_ERROR_TEXTURE1D,
        cs::Error::Texture2D(_) => COMPUSHADY_ERROR_TEXTURE2D,
        cs::Error::Texture3D(_) => COMPUSHADY_ERROR_TEXTURE3D,
        cs::Error::Sampler(_) => COMPUSHADY_ERROR_SAMPLER,
        cs::Error::Heap(_) => COMPUSHADY_ERROR_HEAP,
        cs::Error::Value(_) => COMPUSHADY_ERROR_VALUE,
        cs::Error::Unsupported(_) => COMPUSHADY_ERROR_UNSUPPORTED,
        cs::Error::Backend(_) => COMPUSHADY_ERROR_BACKEND,
        cs::Error::UnknownBackend(_) => COMPUSHADY_ERROR_UNKNOWN_BACKEND,
        cs::Error::Compiler(_) => COMPUSHADY_ERROR_COMPILER,
        cs::Error::Shader { .. } => COMPUSHADY_ERROR_SHADER,
        cs::Error::DeviceLost { .. } => COMPUSHADY_ERROR_DEVICE_LOST,
        cs::Error::Io(_) => COMPUSHADY_ERROR_IO,
    };
    let code = set_error(code, e.to_string());
    if let cs::Error::Shader { diagnostics, .. } = &e {
        let stored = diagnostics
            .iter()
            .map(|d| StoredDiagnostic {
                file: d.file.as_deref().map(c_string),
                line: d.line,
                column: d.column,
                severity: match d.severity {
                    cs::Severity::Error => COMPUSHADY_SEVERITY_ERROR,
                    cs::Severity::Warning => COMPUSHADY_SEVERITY_WARNING,
                    cs::Severity::Note => COMPUSHADY_SEVERITY_NOTE,
                },
                message: c_string(&d.message),
            })
            .collect();
        LAST_DIAGNOSTICS.with(|d| *d.borrow_mut() = stored);
    }
    // After set_error, which clears the previous loss.
    if let cs::Error::DeviceLost { reason, report } = &e {
        let stored = StoredLost { reason: c_string(reason), report: report.as_deref().map(StoredReport::new) };
        LAST_LOST.with(|l| *l.borrow_mut() = Some(stored));
    }
    code
}

fn fail_shader(e: cs::Error) -> i32 {
    match e {
        cs::Error::Compiler(m) => set_error(COMPUSHADY_ERROR_COMPILER, m),
        other => fail(other),
    }
}

/// Run `f`, turning panics and errors into status codes.
fn guard(f: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => COMPUSHADY_OK,
        Ok(Err(code)) => code,
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
            set_error(COMPUSHADY_ERROR_BACKEND, format!("internal error (panic): {msg}"))
        }
    }
}

trait Check<T> {
    fn check(self) -> Result<T, i32>;
}
impl<T> Check<T> for cs::Result<T> {
    fn check(self) -> Result<T, i32> {
        self.map_err(fail)
    }
}

unsafe fn str_arg<'a>(p: *const c_char) -> Result<&'a str, i32> {
    if p.is_null() {
        return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL string".into()));
    }
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|_| set_error(COMPUSHADY_ERROR_VALUE, "string is not valid UTF-8".into()))
}

unsafe fn bytes_arg<'a>(p: *const u8, len: usize) -> &'a [u8] {
    if p.is_null() || len == 0 { &[] } else { unsafe { slice::from_raw_parts(p, len) } }
}

unsafe fn bytes_mut_arg<'a>(p: *mut u8, len: usize) -> &'a mut [u8] {
    if p.is_null() || len == 0 { &mut [] } else { unsafe { slice::from_raw_parts_mut(p, len) } }
}

unsafe fn out<T>(dst: *mut *mut T, value: T) -> Result<(), i32> {
    if dst.is_null() {
        return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL output pointer".into()));
    }
    unsafe { *dst = Box::into_raw(Box::new(value)) };
    Ok(())
}

unsafe fn obj<'a, T>(p: *const T) -> Result<&'a T, i32> {
    unsafe { p.as_ref() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL object".into()))
}

unsafe fn obj_mut<'a, T>(p: *mut T) -> Result<&'a mut T, i32> {
    unsafe { p.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL object".into()))
}

#[cfg_attr(target_os = "android", allow(dead_code))]
unsafe fn put<T>(dst: *mut T, v: T) -> Result<(), i32> {
    unsafe { dst.as_mut() }.map(|d| *d = v).ok_or_else(|| value_error("NULL output pointer".into()))
}

unsafe fn free<T>(p: *mut T) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

// ---------------------------------------------------------------------------------------------
// Library

static VERSION: &CStr = match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
    Ok(v) => v,
    Err(_) => c"",
};

/// Library version.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_version() -> *const c_char {
    VERSION.as_ptr()
}

/// Message of the last error raised on this thread (valid until the next failing call).
#[unsafe(no_mangle)]
pub extern "C" fn compushady_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// What the GPU was doing when the device was lost (`compushady_last_device_lost_report`).
/// Every pointer is valid until the next failing call on this thread.
#[repr(C)]
pub struct CompushadyDeviceLostReport {
    pub reason: *const c_char,
    /// 0 when breadcrumbs were off: every pointer below is then NULL and the counts 0.
    pub has_report: u32,
    /// Label of the command list that was executing ("" when unknown).
    pub list: *const c_char,
    /// The debug groups open in that list, outermost first; NULL when the count is 0.
    pub open_groups: *const *const c_char,
    pub open_group_count: u32,
    /// The last group or marker completed in that list; NULL for none.
    pub last_completed: *const c_char,
    pub has_fault_address: u32,
    pub fault_address: u64,
    /// Labels of resources at or near the fault address; NULL when the count is 0.
    pub fault_resources: *const *const c_char,
    pub fault_resource_count: u32,
    /// Backend-specific text.
    pub details: *const c_char,
    /// The device-wide number of the submission that was executing (0 when unknown): it tells
    /// apart the submissions of one recorded list.
    pub submission: u64,
    /// The kind of the queue the list was submitted to (`CompushadyQueueKind`: 0 main, 1
    /// compute, 2 copy; 0 when unknown).
    pub queue: u32,
}

/// The last device loss (`COMPUSHADY_ERROR_DEVICE_LOST`) raised on this thread; any other failure
/// clears it. Returns `COMPUSHADY_ERROR_VALUE` when there is none, or `out` is NULL, without
/// touching the thread's error state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_last_device_lost_report(out: *mut CompushadyDeviceLostReport) -> i32 {
    let Some(out) = (unsafe { out.as_mut() }) else { return COMPUSHADY_ERROR_VALUE };
    LAST_LOST.with(|l| match l.borrow().as_ref() {
        Some(s) => {
            let mut r = CompushadyDeviceLostReport {
                reason: s.reason.as_ptr(),
                has_report: 0,
                list: ptr::null(),
                open_groups: ptr::null(),
                open_group_count: 0,
                last_completed: ptr::null(),
                has_fault_address: 0,
                fault_address: 0,
                fault_resources: ptr::null(),
                fault_resource_count: 0,
                details: ptr::null(),
                submission: 0,
                queue: 0,
            };
            if let Some(d) = &s.report {
                r.has_report = 1;
                r.list = d.list.as_ptr();
                r.open_groups = if d.open_group_ptrs.is_empty() { ptr::null() } else { d.open_group_ptrs.as_ptr() };
                r.open_group_count = d.open_group_ptrs.len() as u32;
                r.last_completed = d.last_completed.as_ref().map_or(ptr::null(), |c| c.as_ptr());
                r.has_fault_address = d.fault_address.is_some() as u32;
                r.fault_address = d.fault_address.unwrap_or(0);
                r.fault_resources = if d.fault_resource_ptrs.is_empty() { ptr::null() } else { d.fault_resource_ptrs.as_ptr() };
                r.fault_resource_count = d.fault_resource_ptrs.len() as u32;
                r.details = d.details.as_ptr();
                r.submission = d.submission;
                r.queue = d.queue;
            }
            *out = r;
            COMPUSHADY_OK
        }
        None => COMPUSHADY_ERROR_VALUE,
    })
}

static BREADCRUMBS: AtomicBool = AtomicBool::new(false);

/// Record breadcrumbs for device-lost reports on devices discovered afterwards (process wide; off
/// by default, `COMPUSHADY_BREADCRUMBS=1` also turns it on).
#[unsafe(no_mangle)]
pub extern "C" fn compushady_set_breadcrumbs(enable: u32) {
    BREADCRUMBS.store(enable != 0, Ordering::Relaxed);
}

static PIPELINE_CACHE: AtomicBool = AtomicBool::new(false);

/// Keep the driver's pipeline cache on disk for devices discovered afterwards
/// (`BackendOptions::pipeline_cache`; process wide; off by default,
/// `COMPUSHADY_PIPELINE_CACHE=1` also turns it on).
#[unsafe(no_mangle)]
pub extern "C" fn compushady_set_pipeline_cache(enable: u32) {
    PIPELINE_CACHE.store(enable != 0, Ordering::Relaxed);
}

#[repr(C)]
pub struct CompushadyDiagnostic {
    /// NULL: no location.
    pub file: *const c_char,
    pub line: u32,
    pub column: u32,
    /// `COMPUSHADY_SEVERITY_*`.
    pub severity: u32,
    pub message: *const c_char,
}

/// Diagnostics of the last shader compile failure (`COMPUSHADY_ERROR_SHADER`) on this thread;
/// any other failure clears them.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_last_diagnostic_count() -> u32 {
    LAST_DIAGNOSTICS.with(|d| d.borrow().len() as u32)
}

/// Diagnostic `index` of the last shader failure. Its strings stay valid until the next failing
/// call on this thread. A bad index or NULL `out` returns `COMPUSHADY_ERROR_VALUE` without
/// touching the thread's error state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_last_diagnostic(index: u32, out: *mut CompushadyDiagnostic) -> i32 {
    let Some(out) = (unsafe { out.as_mut() }) else { return COMPUSHADY_ERROR_VALUE };
    LAST_DIAGNOSTICS.with(|d| match d.borrow().get(index as usize) {
        Some(s) => {
            *out = CompushadyDiagnostic {
                file: s.file.as_ref().map_or(ptr::null(), |f| f.as_ptr()),
                line: s.line,
                column: s.column,
                severity: s.severity,
                message: s.message.as_ptr(),
            };
            COMPUSHADY_OK
        }
        None => COMPUSHADY_ERROR_VALUE,
    })
}

/// Release a string returned by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

fn owned_string(s: String) -> *mut c_char {
    CString::new(s.replace('\0', " ")).unwrap_or_default().into_raw()
}

/// Comma separated names of the backends in this build (free with `compushady_string_free`).
#[unsafe(no_mangle)]
pub extern "C" fn compushady_available_backends() -> *mut c_char {
    owned_string(BackendKind::available().iter().map(|b| b.name()).collect::<Vec<_>>().join(","))
}

/// The platform's preferred backend name (free with `compushady_string_free`).
#[unsafe(no_mangle)]
pub extern "C" fn compushady_default_backend() -> *mut c_char {
    owned_string(BackendKind::platform_default().name().to_string())
}

// ---------------------------------------------------------------------------------------------
// Shader cache (`compushady::shaders::cache`)

/// `compushady::shaders::cache::CacheStats`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompushadyShaderCacheStats {
    /// Compiles this process answered from the cache.
    pub hits: u64,
    /// Compiles that found no usable entry.
    pub misses: u64,
    /// Entries in the cache directory.
    pub entries: u64,
    /// Their size in bytes.
    pub bytes: u64,
}

/// Hits and misses of this process, entries and bytes of the cache directory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_cache_stats(stats: *mut CompushadyShaderCacheStats) -> i32 {
    guard(|| {
        let out = unsafe { stats.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL output pointer".into()))?;
        let s = cs::shaders::cache::stats();
        *out = CompushadyShaderCacheStats { hits: s.hits, misses: s.misses, entries: s.entries, bytes: s.bytes };
        Ok(())
    })
}

/// Delete every entry of the shader cache.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_shader_cache_clear() -> i32 {
    guard(|| cs::shaders::cache::clear().check())
}

/// The cache directory, NULL while the cache is off (free with `compushady_string_free`).
#[unsafe(no_mangle)]
pub extern "C" fn compushady_shader_cache_dir() -> *mut c_char {
    catch_unwind(cs::shaders::cache::dir).ok().flatten().map_or(ptr::null_mut(), |d| owned_string(d.to_string_lossy().into_owned()))
}

/// Use `dir` as the cache directory and turn the cache on, whatever the environment says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_cache_set_dir(dir: *const c_char) -> i32 {
    guard(|| {
        cs::shaders::cache::set_dir(unsafe { str_arg(dir) }?);
        Ok(())
    })
}

/// Turn the shader cache on (non-zero) or off, whatever `COMPUSHADY_CACHE` says.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_shader_cache_set_enabled(enabled: i32) -> i32 {
    guard(|| {
        cs::shaders::cache::set_enabled(enabled != 0);
        Ok(())
    })
}

/// The size cap of the shader cache in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_shader_cache_max_size() -> u64 {
    catch_unwind(cs::shaders::cache::max_size).unwrap_or(0)
}

/// Set the size cap: past it, the least recently used entries are deleted.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_shader_cache_set_max_size(bytes: u64) -> i32 {
    guard(|| {
        cs::shaders::cache::set_max_size(bytes);
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------------
// Devices

pub struct CompushadyDeviceList(Vec<cs::Device>);
pub struct CompushadyDevice(cs::Device);

#[repr(C)]
pub struct CompushadyDeviceInfo {
    pub name: [c_char; 256],
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_hardware: u32,
    pub is_discrete: u32,
    pub shader_binary_type: u32,
    /// 1 when `luid` holds the adapter's LUID (`DeviceInfo::luid`), 0 when it has none.
    pub has_luid: u32,
    pub luid: [u8; 8],
}

/// Enumerate the devices of `backend` ("vulkan", "d3d12", "metal").
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_list_create(backend: *const c_char, debug: u32, list: *mut *mut CompushadyDeviceList) -> i32 {
    guard(|| {
        let name = unsafe { str_arg(backend)? };
        let kind = BackendKind::from_name(name)
            .filter(|k| BackendKind::available().contains(k))
            .ok_or_else(|| set_error(COMPUSHADY_ERROR_UNKNOWN_BACKEND, format!("backend '{name}' is not available in this build")))?;
        let devices = cs::Device::discover_with(kind, BackendOptions { debug: debug != 0, breadcrumbs: BREADCRUMBS.load(Ordering::Relaxed), pipeline_cache: PIPELINE_CACHE.load(Ordering::Relaxed), ..Default::default() }).check()?;
        unsafe { out(list, CompushadyDeviceList(devices)) }
    })
}

/// The device of one adapter of `backend`, creating nothing on the others
/// (`Device::open_with`): by LUID when `luid` is not NULL (8 bytes, as
/// `CompushadyDeviceInfo::luid`), else the `index`-th adapter of the API's enumeration.
/// `COMPUSHADY_ERROR_VALUE` when there is no such adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_open(backend: *const c_char, debug: u32, luid: *const u8, index: u32, device: *mut *mut CompushadyDevice) -> i32 {
    guard(|| {
        let name = unsafe { str_arg(backend)? };
        let kind = BackendKind::from_name(name)
            .filter(|k| BackendKind::available().contains(k))
            .ok_or_else(|| set_error(COMPUSHADY_ERROR_UNKNOWN_BACKEND, format!("backend '{name}' is not available in this build")))?;
        let adapter = match unsafe { luid.cast::<[u8; 8]>().as_ref() } {
            Some(l) => cs::AdapterSelector::Luid(*l),
            None => cs::AdapterSelector::Index(index),
        };
        let options = BackendOptions { debug: debug != 0, breadcrumbs: BREADCRUMBS.load(Ordering::Relaxed), pipeline_cache: PIPELINE_CACHE.load(Ordering::Relaxed), ..Default::default() };
        let d = cs::Device::open_with(kind, adapter, options).check()?;
        unsafe { out(device, CompushadyDevice(d)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_list_len(list: *const CompushadyDeviceList) -> u32 {
    unsafe { list.as_ref() }.map_or(0, |l| l.0.len() as u32)
}

/// A new handle to the `index`-th device of the list (free with `compushady_device_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_list_get(list: *const CompushadyDeviceList, index: u32, device: *mut *mut CompushadyDevice) -> i32 {
    guard(|| {
        let list = unsafe { obj(list)? };
        let d = list.0.get(index as usize).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid device index {index}")))?;
        unsafe { out(device, CompushadyDevice(d.clone())) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_list_free(list: *mut CompushadyDeviceList) {
    unsafe { free(list) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_free(device: *mut CompushadyDevice) {
    unsafe { free(device) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_info(device: *const CompushadyDevice, info: *mut CompushadyDeviceInfo) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let info = unsafe { info.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL info".into()))?;
        let i = d.0.info();
        info.name = [0; 256];
        for (dst, src) in info.name.iter_mut().zip(i.name.bytes().take(255)) {
            *dst = src as c_char;
        }
        info.dedicated_video_memory = i.dedicated_video_memory;
        info.dedicated_system_memory = i.dedicated_system_memory;
        info.shared_system_memory = i.shared_system_memory;
        info.vendor_id = i.vendor_id;
        info.device_id = i.device_id;
        info.is_hardware = i.is_hardware as u32;
        info.is_discrete = i.is_discrete as u32;
        info.shader_binary_type = d.0.shader_binary_type() as u32;
        info.has_luid = i.luid.is_some() as u32;
        info.luid = i.luid.unwrap_or_default();
        Ok(())
    })
}

/// Backend name of a device (static string).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_backend(device: *const CompushadyDevice) -> *const c_char {
    match unsafe { device.as_ref() }.map(|d| d.0.backend()) {
        Some(BackendKind::Vulkan) => c"vulkan".as_ptr(),
        Some(BackendKind::D3D12) => c"d3d12".as_ptr(),
        Some(BackendKind::Metal) => c"metal".as_ptr(),
        Some(BackendKind::WebGpu) => c"webgpu".as_ptr(),
        Some(BackendKind::WebGl2) => c"webgl2".as_ptr(),
        None => c"".as_ptr(),
    }
}

/// Pending debug messages, newline separated (free with `compushady_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_debug_messages(device: *const CompushadyDevice) -> *mut c_char {
    owned_string(unsafe { device.as_ref() }.map(|d| d.0.debug_messages().join("\n")).unwrap_or_default())
}

// ---------------------------------------------------------------------------------------------
// Heaps, resources, samplers

pub struct CompushadyHeap(cs::Heap);
pub struct CompushadyResource(cs::Resource);
pub struct CompushadySampler(cs::Sampler);

fn heap_type(v: u32, err: fn(String) -> cs::Error) -> Result<cs::HeapType, i32> {
    cs::HeapType::from_u32(v).ok_or_else(|| fail(err(format!("Invalid heap type: {v}"))))
}

unsafe fn heap_arg(heap: *const CompushadyHeap, offset: u64) -> Option<(cs::Heap, u64)> {
    unsafe { heap.as_ref() }.map(|h| (h.0.clone(), offset))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_heap(device: *const CompushadyDevice, heap_type_id: u32, size: u64, heap: *mut *mut CompushadyHeap) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let h = d.0.create_heap(heap_type(heap_type_id, cs::Error::Heap)?, size).check()?;
        unsafe { out(heap, CompushadyHeap(h)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_heap_info(heap: *const CompushadyHeap, heap_type: *mut u32, size: *mut u64) -> i32 {
    guard(|| {
        let h = unsafe { obj(heap)? };
        unsafe {
            if let Some(t) = heap_type.as_mut() {
                *t = h.0.heap_type() as u32;
            }
            if let Some(s) = size.as_mut() {
                *s = h.0.size();
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_heap_free(heap: *mut CompushadyHeap) {
    unsafe { free(heap) }
}

/// 1 once the device is lost (`COMPUSHADY_ERROR_DEVICE_LOST` from every fallible call).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_is_lost(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.is_lost()) as u32
}

/// Mark the device lost with `reason`, as a backend would (tests).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_debug_lose(device: *const CompushadyDevice, reason: *const c_char) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        d.0.debug_lose(unsafe { str_arg(reason)? });
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------------
// Timestamps

pub struct CompushadyTimestamps(cs::TimestampQueries);

/// `count` timestamp slots; `COMPUSHADY_ERROR_UNSUPPORTED` where the device has none
/// (`compushady_device_has_timestamps`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_timestamps(device: *const CompushadyDevice, count: u32, out_queries: *mut *mut CompushadyTimestamps) -> i32 {
    guard(|| {
        let q = unsafe { obj(device)? }.0.create_timestamps(count).check()?;
        unsafe { out(out_queries, CompushadyTimestamps(q)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_timestamps_free(queries: *mut CompushadyTimestamps) {
    unsafe { free(queries) }
}

/// Nanoseconds per tick of resolved timestamps (0 for a NULL device).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_timestamp_period_ns(device: *const CompushadyDevice) -> f64 {
    unsafe { device.as_ref() }.map_or(0.0, |d| d.0.timestamp_period_ns())
}

/// 1 when the device can write timestamps.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_timestamps(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().timestamps) as u32
}

/// 1 when shaders can use 64-bit integer atomics on storage buffers (`Capabilities::int64_atomics`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_int64_atomics(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().int64_atomics) as u32
}

/// 1 when shaders can use 64-bit integer atomics on group-shared memory too
/// (`Capabilities::int64_atomics_shared`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_int64_atomics_shared(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().int64_atomics_shared) as u32
}

/// 1 when shaders can use unsigned 64-bit atomic min and max on storage buffers, their original
/// value unread (`Capabilities::int64_atomics_min_max`: also on Metal from M2 GPUs).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_int64_atomics_min_max(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().int64_atomics_min_max) as u32
}

/// 1 when `dx::MaybeReorderThread(hint, bits)` in a ray generation shader regroups threads
/// (`Capabilities::shader_execution_reordering`); every device compiles the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_shader_execution_reordering(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().shader_execution_reordering) as u32
}

/// 1 when `dx::HitObject` in ray tracing libraries uses the device's own hit objects
/// (`Capabilities::hit_objects`); every device with ray tracing pipelines compiles it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_hit_objects(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().hit_objects) as u32
}

/// Create a buffer. `format` 0 = untyped; `heap` may be NULL.
/// Dynamic constant buffers (`dynamic_cbv` of the create functions, `Capabilities::dynamic_constant_buffers`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_dynamic_constant_buffers(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().dynamic_constant_buffers) as u32
}

/// Indirect draws take a `count` buffer (`Capabilities::draw_indirect_count`): D3D12, Vulkan
/// with `VK_KHR_draw_indirect_count`. Without it a non-NULL `count` is
/// `COMPUSHADY_ERROR_UNSUPPORTED`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_draw_indirect_count(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().draw_indirect_count) as u32
}

/// TLASes in descriptor heaps and bindless slots (`Capabilities::heap_acceleration_structures`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_heap_acceleration_structures(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().heap_acceleration_structures) as u32
}

/// 1 when buffers and textures can be created shared and shared memory imported
/// (`Capabilities::shared_memory`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_shared_memory(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().shared_memory) as u32
}

/// Bit of the `sparse` argument and field of the create functions: a sparse resource.
pub const COMPUSHADY_RESOURCE_SPARSE: u32 = 1;
/// Bit of the `sparse` argument and field of the create functions: a shared resource, whose
/// memory `compushady_resource_export_shared` exports.
pub const COMPUSHADY_RESOURCE_SHARED: u32 = 2;
/// Bit of the `sparse` field of `CompushadyTextureDesc`: a subsampled texture, the target of
/// render passes with a density map (`compushady_device_create_density_map`) on devices
/// without `CompushadyDensityMapLimits.plain_targets`. A 2D texture of one mip and one sample,
/// read as an SRV through a subsampled sampler (`compushady_device_create_sampler3`);
/// `COMPUSHADY_ERROR_UNSUPPORTED` without `compushady_device_has_density_map`.
pub const COMPUSHADY_RESOURCE_SUBSAMPLED: u32 = 4;

/// What every buffer view offset is a multiple of (`Limits::min_buffer_view_offset_alignment`);
/// 0 for a NULL device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_min_buffer_view_offset_alignment(device: *const CompushadyDevice) -> u64 {
    unsafe { device.as_ref() }.map_or(0, |d| d.0.limits().min_buffer_view_offset_alignment)
}

/// `sparse` is a combination of `COMPUSHADY_RESOURCE_SPARSE` (1) and `COMPUSHADY_RESOURCE_SHARED`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_buffer(
    device: *const CompushadyDevice,
    heap_type_id: u32,
    size: u64,
    stride: u32,
    format: u32,
    heap: *const CompushadyHeap,
    heap_offset: u64,
    sparse: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = cs::BufferDesc {
            size,
            heap_type: heap_type(heap_type_id, cs::Error::Buffer)?,
            stride,
            format: (format > 0).then_some(cs::Format(format)),
            sparse: sparse & COMPUSHADY_RESOURCE_SPARSE != 0,
            shared: sparse & COMPUSHADY_RESOURCE_SHARED != 0,
            index_only: false,
        };
        let heap = unsafe { heap_arg(heap, heap_offset) };
        let r = d.0.create_buffer_placed(desc, heap.as_ref().map(|(h, o)| (h, *o))).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// A texture description for `compushady_device_create_texture2`. `dimension` is 1, 2 or 3;
/// `sparse` is a combination of `COMPUSHADY_RESOURCE_SPARSE` (1), `COMPUSHADY_RESOURCE_SHARED`
/// (2) and `COMPUSHADY_RESOURCE_SUBSAMPLED` (4).
#[repr(C)]
pub struct CompushadyTextureDesc {
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub slices: u32,
    pub mips: u32,
    pub format: u32,
    pub sparse: u32,
    pub mutable_format: u32,
}

unsafe fn texture_desc(desc: *const CompushadyTextureDesc) -> Result<cs::TextureDesc, i32> {
    let t = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL texture description".into()))?;
    let mut desc = match t.dimension {
        1 => cs::TextureDesc::d1(t.width, cs::Format(t.format)),
        2 => cs::TextureDesc::d2(t.width, t.height, cs::Format(t.format)),
        3 => cs::TextureDesc::d3(t.width, t.height, t.depth, cs::Format(t.format)),
        v => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid texture dimension {v}"))),
    };
    desc.slices = t.slices;
    desc.sparse = t.sparse & COMPUSHADY_RESOURCE_SPARSE != 0;
    desc.shared = t.sparse & COMPUSHADY_RESOURCE_SHARED != 0;
    desc.subsampled = t.sparse & COMPUSHADY_RESOURCE_SUBSAMPLED != 0;
    desc.mips = t.mips;
    desc.mutable_format = t.mutable_format != 0;
    Ok(desc)
}

/// Writes `device` as a `NativeDevice` (104 bytes on 64-bit: version, backend, handles[8],
/// features, queue_lock{ctx, lock, unlock}) for another copy of compushady in the process. The
/// device must outlive every device adopted from it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_export_native(device: *const CompushadyDevice, native: *mut cs::NativeDevice) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let n = d.0.export_native().check()?;
        let dst = unsafe { native.as_mut() }.ok_or_else(|| value_error("NULL native device".into()))?;
        *dst = n;
        Ok(())
    })
}

/// Adopts the device `native` exported by another copy (`compushady_device_export_native`).
/// UNSUPPORTED (naming both versions) when `native->version` is not this copy's. Freeing the
/// adopted device and everything made from it blocks until its waits with other devices
/// (`compushady_queue_wait`) are over.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_native(native: *const cs::NativeDevice, device: *mut *mut CompushadyDevice) -> i32 {
    guard(|| {
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("NULL native device".into()))?;
        let d = unsafe { cs::Device::adopt_native(n) }.check()?;
        unsafe { out(device, CompushadyDevice(d)) }
    })
}

/// Writes `resource` as a `NativeResource` (40 bytes: version, handles[2], offset, state) for the
/// other copy sharing its device. From now on it rests in COMMON between submissions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_export_native(resource: *const CompushadyResource, native: *mut cs::NativeResource) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let n = r.0.export_native().check()?;
        let dst = unsafe { native.as_mut() }.ok_or_else(|| value_error("NULL native resource".into()))?;
        *dst = n;
        Ok(())
    })
}

/// A buffer exported by the other copy sharing `device`, of the given heap type, size, stride
/// and format (as `compushady_device_create_buffer`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_buffer(
    device: *const CompushadyDevice,
    native: *const cs::NativeResource,
    heap_type_id: u32,
    size: u64,
    stride: u32,
    format: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("NULL native resource".into()))?;
        let desc = cs::BufferDesc {
            size,
            heap_type: heap_type(heap_type_id, cs::Error::Buffer)?,
            stride,
            format: (format > 0).then_some(cs::Format(format)),
            sparse: false,
            shared: false,
            index_only: false,
        };
        let r = unsafe { d.0.adopt_buffer(n, desc) }.check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// A texture exported by the other copy sharing `device`, of `desc` (as
/// `compushady_device_create_texture2`; `sparse` must be 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_texture(
    device: *const CompushadyDevice,
    native: *const cs::NativeResource,
    desc: *const CompushadyTextureDesc,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("NULL native resource".into()))?;
        let desc = unsafe { texture_desc(desc)? };
        let r = unsafe { d.0.adopt_texture(n, desc) }.check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// A density map someone else made and owns, of `width` x `height` texels: the image an OpenXR
/// runtime hands out for a foveated swapchain (`XrSwapchainImageFoveationVulkanFB`). `native`
/// is filled by hand: `version` 1, `handles[0]` the `VkImage` (R8G8_UNORM, FRAGMENT_DENSITY_MAP
/// usage), `handles[1]` and `offset` 0, `state` `COMPUSHADY_NATIVE_STATE_DENSITY_MAP`: the image
/// is in FRAGMENT_DENSITY_MAP_OPTIMAL_EXT and stays there. Render passes take the result with
/// `compushady_command_list_set_density_map`; it is never written or copied here. The image
/// outlives the result and every submission that uses it. Vulkan devices with density maps
/// only (`COMPUSHADY_ERROR_UNSUPPORTED` otherwise).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_density_map(
    device: *const CompushadyDevice,
    native: *const cs::NativeResource,
    width: u32,
    height: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    unsafe { compushady_device_adopt_density_map_array(device, native, width, height, 1, resource) }
}

/// `compushady_device_adopt_density_map` for an image of `slices` layers, one per view of the
/// multiview passes that take it (what an OpenXR runtime gives for a stereo swapchain).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_density_map_array(
    device: *const CompushadyDevice,
    native: *const cs::NativeResource,
    width: u32,
    height: u32,
    slices: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("NULL native resource".into()))?;
        let r = unsafe { d.0.adopt_density_map_array(n, width, height, slices) }.check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// `state` of a native resource handed to `compushady_device_adopt_density_map`.
pub const COMPUSHADY_NATIVE_STATE_DENSITY_MAP: u32 = cs::NATIVE_STATE_DENSITY_MAP;

/// Writes the memory of `resource`, created shared, as a `SharedMemory` (80 bytes: version,
/// handle_type, handle, size, offset, dedicated, memory_type, dimension, format, width, height,
/// depth, slices, mips, mutable_format, resource_size) for another API or device to import:
/// CUDA, Vulkan, D3D12, or `compushady_device_import_buffer`. Every call writes a new handle,
/// the caller's to close (`compushady_shared_memory_close`). Wait for the work that writes the
/// resource before the importer reads it (`compushady_device_wait_idle`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_export_shared(resource: *const CompushadyResource, shared: *mut cs::SharedMemory) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let dst = unsafe { shared.as_mut() }.ok_or_else(|| value_error("NULL shared memory".into()))?;
        *dst = r.0.export_shared().check()?;
        Ok(())
    })
}

/// Closes the handle of a `SharedMemory` (not a file descriptor an importer took over).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_memory_close(shared: *const cs::SharedMemory) -> i32 {
    guard(|| {
        let s = unsafe { shared.as_ref() }.ok_or_else(|| value_error("NULL shared memory".into()))?;
        unsafe { s.close() }.check()
    })
}

/// 1 when timeline fences can be shared with other devices and APIs
/// (`Capabilities::shared_fences`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_shared_fences(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().shared_fences) as u32
}

/// A 64-bit timeline fence shared with other devices and APIs.
pub struct CompushadySharedTimeline(cs::SharedTimeline);

/// A timeline fence of `device` at `initial` that other devices and APIs can import
/// (`compushady_shared_timeline_export`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_shared_fence(device: *const CompushadyDevice, initial: u64, timeline: *mut *mut CompushadySharedTimeline) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let t = d.0.create_shared_fence(initial).check()?;
        unsafe { out(timeline, CompushadySharedTimeline(t)) }
    })
}

/// A timeline fence of `device` over the one a `SharedFence` (16 bytes: version, handle_type,
/// handle) names: a D3D12 or D3D11 fence (`SHARED_FENCE_D3D12_FENCE`, 0x8) or a Vulkan
/// semaphore (`OPAQUE_WIN32`, 0x2; `OPAQUE_FD`, 0x1, which the import takes over).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_import_fence(device: *const CompushadyDevice, shared: *const cs::SharedFence, timeline: *mut *mut CompushadySharedTimeline) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let s = unsafe { shared.as_ref() }.ok_or_else(|| value_error("NULL shared fence".into()))?;
        let t = unsafe { d.0.import_fence(s) }.check()?;
        unsafe { out(timeline, CompushadySharedTimeline(t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_timeline_free(timeline: *mut CompushadySharedTimeline) {
    unsafe { free(timeline) }
}

/// The value the fence has reached.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_timeline_value(timeline: *const CompushadySharedTimeline, value: *mut u64) -> i32 {
    guard(|| {
        let t = unsafe { obj(timeline)? };
        let v = t.0.value().check()?;
        if let Some(value) = unsafe { value.as_mut() } {
            *value = v;
        }
        Ok(())
    })
}

/// Set the value from the CPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_timeline_signal(timeline: *const CompushadySharedTimeline, value: u64) -> i32 {
    guard(|| unsafe { obj(timeline)? }.0.signal(value).check())
}

/// Block until the fence reaches `value`, at most `timeout_ns` (`UINT64_MAX`: no limit);
/// `reached` (may be NULL) is 0 on timeout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_timeline_wait(timeline: *const CompushadySharedTimeline, value: u64, timeout_ns: u64, reached: *mut u32) -> i32 {
    guard(|| {
        let t = unsafe { obj(timeline)? };
        let timeout = (timeout_ns != u64::MAX).then(|| std::time::Duration::from_nanos(timeout_ns));
        let r = t.0.wait(value, timeout).check()?;
        if let Some(reached) = unsafe { reached.as_mut() } {
            *reached = r as u32;
        }
        Ok(())
    })
}

/// Writes a new OS handle of the fence as a `SharedFence`, the caller's to close
/// (`compushady_shared_fence_close`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_timeline_export(timeline: *const CompushadySharedTimeline, shared: *mut cs::SharedFence) -> i32 {
    guard(|| {
        let t = unsafe { obj(timeline)? };
        let dst = unsafe { shared.as_mut() }.ok_or_else(|| value_error("NULL shared fence".into()))?;
        *dst = t.0.export_shared().check()?;
        Ok(())
    })
}

/// Closes the handle of a `SharedFence` (not a file descriptor an import took over).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shared_fence_close(shared: *const cs::SharedFence) -> i32 {
    guard(|| {
        let s = unsafe { shared.as_ref() }.ok_or_else(|| value_error("NULL shared fence".into()))?;
        unsafe { s.close() }.check()
    })
}

/// A buffer of `device` over the memory `shared` names, of the exporter's size, stride and
/// format (as `compushady_device_create_buffer`). The handle stays the caller's, except a file
/// descriptor, which a successful import takes over.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_import_buffer(
    device: *const CompushadyDevice,
    shared: *const cs::SharedMemory,
    size: u64,
    stride: u32,
    format: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let s = unsafe { shared.as_ref() }.ok_or_else(|| value_error("NULL shared memory".into()))?;
        let desc = cs::BufferDesc { size, stride, format: (format > 0).then_some(cs::Format(format)), shared: true, ..Default::default() };
        let r = unsafe { d.0.import_buffer(s, desc) }.check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// As `compushady_device_import_buffer`, for a texture of `desc` (the exporter's).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_import_texture(
    device: *const CompushadyDevice,
    shared: *const cs::SharedMemory,
    desc: *const CompushadyTextureDesc,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let s = unsafe { shared.as_ref() }.ok_or_else(|| value_error("NULL shared memory".into()))?;
        let desc = unsafe { texture_desc(desc)? };
        let r = unsafe { d.0.import_texture(s, desc) }.check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// 1 when the device takes part in buffers several GPUs share
/// (`Capabilities::cross_device_buffers`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_cross_device_buffers(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().cross_device_buffers) as u32
}

/// One block of system RAM of `size` bytes as a buffer of each of the `count` devices: `buffers`
/// receives `count` resources in their order, or nothing on failure. Before a device reads what
/// another wrote, or writes what another still reads or writes, its queue must wait for that
/// work's fence (`compushady_queue_wait`). Wait for the GPU's work before reading or writing the
/// memory from the CPU, as with Readback buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_create_cross_device_buffer(
    devices: *const *const CompushadyDevice,
    count: usize,
    size: u64,
    stride: u32,
    format: u32,
    buffers: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        if devices.is_null() || buffers.is_null() {
            return Err(value_error("NULL devices or buffers".into()));
        }
        let list = unsafe { slice::from_raw_parts(devices, count) }.iter().map(|d| unsafe { obj(*d) }.map(|d| &d.0)).collect::<Result<Vec<_>, _>>()?;
        let desc = cs::BufferDesc { size, stride, format: (format > 0).then_some(cs::Format(format)), ..Default::default() };
        for (i, r) in cs::Device::create_cross_device_buffer(&list, &desc).check()?.into_iter().enumerate() {
            unsafe { out(buffers.add(i), CompushadyResource(r))? };
        }
        Ok(())
    })
}

/// Create a texture from a description; `heap` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_texture2(
    device: *const CompushadyDevice,
    desc: *const CompushadyTextureDesc,
    heap: *const CompushadyHeap,
    heap_offset: u64,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { texture_desc(desc)? };
        let heap = unsafe { heap_arg(heap, heap_offset) };
        let r = d.0.create_texture_placed(desc, heap.as_ref().map(|(h, o)| (h, *o))).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// Create a texture. `dimension` is 1, 2 or 3; `heap` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_texture(
    device: *const CompushadyDevice,
    dimension: u32,
    width: u32,
    height: u32,
    depth: u32,
    slices: u32,
    format: u32,
    heap: *const CompushadyHeap,
    heap_offset: u64,
    sparse: u32,
    mips: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    let desc = CompushadyTextureDesc { dimension, width, height, depth, slices, mips, format, sparse, mutable_format: 0 };
    unsafe { compushady_device_create_texture2(device, &desc, heap, heap_offset, resource) }
}

/// Create a multisampled 2D texture: a render or depth target of `samples` (2, 4 or 8, one of
/// `compushady_device_sample_counts`) samples per pixel, with one mip and one slice, never in a
/// heap. It is drawn into, read sample by sample (`Texture2DMS`) and resolved
/// (`compushady_resource_resolve_to`); `samples` 1 is an ordinary texture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_texture_multisampled(
    device: *const CompushadyDevice,
    width: u32,
    height: u32,
    format: u32,
    samples: u32,
    resource: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let r = d.0.create_texture(cs::TextureDesc::d2(width, height, cs::Format(format)).with_samples(samples)).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// The sample counts a texture of `format` can have on `device`, as a mask of the counts
/// themselves (1 | 2 | 4 | 8): 1 alone when the format cannot be multisampled, 0 for a format
/// the device lacks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_sample_counts(device: *const CompushadyDevice, format: u32, counts: *mut u32) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let dst = unsafe { counts.as_mut() }.ok_or_else(|| value_error("NULL counts".into()))?;
        *dst = d.0.sample_counts(cs::Format(format)).into_iter().fold(0, |m, n| m | n);
        Ok(())
    })
}

/// The samples per pixel of a texture (1 unless it was created multisampled; 1 for a buffer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_samples(resource: *const CompushadyResource, samples: *mut u32) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let dst = unsafe { samples.as_mut() }.ok_or_else(|| value_error("NULL samples".into()))?;
        *dst = r.0.samples();
        Ok(())
    })
}

/// Resolve the multisampled colour texture `src` into `dst`, an ordinary 2D texture of the same
/// format and size (one mip, one slice): each pixel becomes the average of its samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_resolve_to(src: *const CompushadyResource, dst: *const CompushadyResource) -> i32 {
    guard(|| {
        let (s, d) = unsafe { (obj(src)?, obj(dst)?) };
        s.0.resolve_to(&d.0).check()
    })
}

/// Queue `compushady_resource_resolve_to` without waiting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_resolve_to_submit(src: *const CompushadyResource, dst: *const CompushadyResource, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let (s, d) = unsafe { (obj(src)?, obj(dst)?) };
        let f = s.0.resolve_to_submit(&d.0).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_free(resource: *mut CompushadyResource) {
    unsafe { free(resource) }
}

#[repr(C)]
pub struct CompushadyResourceInfo {
    pub size: u64,
    pub heap_size: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub slices: u32,
    pub row_pitch: u32,
    pub stride: u32,
    pub heap_type: u32,
    pub is_buffer: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tiles_z: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tile_depth: u32,
    pub mips: u32,
}

/// The description of a texture (as `compushady_device_create_texture2` takes it): its
/// dimension, format, size, slices and mips. A buffer is a value error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_texture_desc(resource: *const CompushadyResource, desc: *mut CompushadyTextureDesc) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let desc = unsafe { desc.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL texture description".into()))?;
        let t = r.0.info().texture.ok_or_else(|| value_error("the resource is a buffer".into()))?;
        *desc = CompushadyTextureDesc {
            dimension: match t.dimension {
                cs::TextureDimension::D1 => 1,
                cs::TextureDimension::D2 => 2,
                cs::TextureDimension::D3 => 3,
            },
            width: t.width,
            height: t.height,
            depth: t.depth,
            slices: t.slices,
            mips: t.mips,
            format: t.format.0,
            sparse: t.sparse as u32 * COMPUSHADY_RESOURCE_SPARSE | t.shared as u32 * COMPUSHADY_RESOURCE_SHARED,
            mutable_format: t.mutable_format as u32,
        };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_info(resource: *const CompushadyResource, info: *mut CompushadyResourceInfo) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let info = unsafe { info.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL info".into()))?;
        let i = r.0.info();
        let t = r.0.tiles();
        *info = CompushadyResourceInfo {
            size: i.size,
            heap_size: i.heap_size,
            width: i.width(),
            height: i.height(),
            depth: i.depth(),
            slices: i.slices(),
            row_pitch: i.row_pitch,
            stride: i.buffer.map_or(0, |b| b.stride),
            heap_type: i.heap_type as u32,
            is_buffer: i.is_buffer() as u32,
            tiles_x: t.tiles_x,
            tiles_y: t.tiles_y,
            tiles_z: t.tiles_z,
            tile_width: t.tile_width,
            tile_height: t.tile_height,
            tile_depth: t.tile_depth,
            mips: i.mips(),
        };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_upload(resource: *const CompushadyResource, data: *const u8, len: usize, offset: u64) -> i32 {
    guard(|| unsafe { obj(resource)? }.0.upload(unsafe { bytes_arg(data, len) }, offset).check())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_upload2d(resource: *const CompushadyResource, data: *const u8, len: usize, pitch: u32, width: u32, height: u32, bytes_per_pixel: u32) -> i32 {
    guard(|| unsafe { obj(resource)? }.0.upload2d(unsafe { bytes_arg(data, len) }, pitch, width, height, bytes_per_pixel).check())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_upload_chunked(resource: *const CompushadyResource, data: *const u8, len: usize, stride: u32, filler: *const u8, filler_len: usize) -> i32 {
    guard(|| {
        unsafe { obj(resource)? }
            .0
            .upload_chunked(unsafe { bytes_arg(data, len) }, stride, unsafe { bytes_arg(filler, filler_len) })
            .check()
    })
}

/// Read `size` bytes at `offset` into `dst` (`size == 0` reads to the end; `dst_len` must fit).
/// `written` receives the number of bytes copied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_readback(resource: *const CompushadyResource, size: u64, offset: u64, dst: *mut u8, dst_len: usize, written: *mut usize) -> i32 {
    guard(|| {
        // Straight into `dst` (`readback_into`), not through `readback`'s Vec: one copy, no allocation.
        let r = &unsafe { obj(resource)? }.0;
        let total = r.size();
        let size = if size == 0 { total.saturating_sub(offset) } else { size };
        if offset.checked_add(size).is_none_or(|end| end > total) {
            return Err(set_error(
                COMPUSHADY_ERROR_VALUE,
                format!("requested buffer out of bounds: (offset {offset}) {size} (expected no more than {total})"),
            ));
        }
        let dst = unsafe { bytes_mut_arg(dst, dst_len) };
        if (dst.len() as u64) < size {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("destination too small ({} < {})", dst.len(), size)));
        }
        let size = size as usize;
        // also for 0 bytes: the device and heap checks still apply
        r.readback_into(&mut dst[..size], offset).check()?;
        if let Some(w) = unsafe { written.as_mut() } {
            *w = size;
        }
        Ok(())
    })
}

/// Read into `dst` up to its length or the end of the resource.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_readback_into(resource: *const CompushadyResource, dst: *mut u8, dst_len: usize, offset: u64) -> i32 {
    guard(|| unsafe { obj(resource)? }.0.readback_into(unsafe { bytes_mut_arg(dst, dst_len) }, offset).check())
}

/// The address and size of a host-visible buffer's own memory (no copy). Valid until the
/// resource is freed; every call returns the same address.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_map(resource: *const CompushadyResource, data: *mut *mut u8, size: *mut u64) -> i32 {
    guard(|| {
        if data.is_null() || size.is_null() {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL output pointer".into()));
        }
        // The `Mapped` is dropped here: the address stays valid while the caller holds the resource.
        let mapped = unsafe { obj(resource)? }.0.map().check()?;
        unsafe {
            *data = mapped.as_ptr();
            *size = mapped.len() as u64;
        }
        Ok(())
    })
}

/// Read rows laid out with `pitch` into `dst` (must hold `width * height * bytes_per_pixel`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_readback2d(resource: *const CompushadyResource, pitch: u32, width: u32, height: u32, bytes_per_pixel: u32, dst: *mut u8, dst_len: usize) -> i32 {
    guard(|| {
        let data = unsafe { obj(resource)? }.0.readback2d(pitch, width, height, bytes_per_pixel).check()?;
        let dst = unsafe { bytes_mut_arg(dst, dst_len) };
        if dst.len() < data.len() {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("destination too small ({} < {})", dst.len(), data.len())));
        }
        dst[..data.len()].copy_from_slice(&data);
        Ok(())
    })
}

#[repr(C)]
pub struct CompushadyCopyRegion {
    pub size: u64,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub src_z: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_z: u32,
    pub src_slice: u32,
    pub dst_slice: u32,
    pub src_mip: u32,
    pub dst_mip: u32,
    /// 0 All, 1 Depth, 2 Stencil, 3 Y, 4 Uv.
    pub src_plane: u32,
    pub dst_plane: u32,
}

/// GPU copy; `region` may be NULL (whole resource).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_copy_to(src: *const CompushadyResource, dst: *const CompushadyResource, region: *const CompushadyCopyRegion) -> i32 {
    guard(|| {
        let (s, d) = unsafe { (obj(src)?, obj(dst)?) };
        let r = copy_region(unsafe { region.as_ref() })?;
        s.0.copy_to(&d.0, &r).check()
    })
}

/// Map a tile of a sparse resource to `heap` at `heap_offset` (NULL heap unmaps it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_bind_tile(resource: *const CompushadyResource, x: u32, y: u32, z: u32, heap: *const CompushadyHeap, heap_offset: u64, slice: u32) -> i32 {
    guard(|| {
        let heap = unsafe { heap_arg(heap, heap_offset) };
        unsafe { obj(resource)? }.0.bind_tile(x, y, z, heap.as_ref().map(|(h, o)| (h, *o)), slice).check()
    })
}

/// A sampler description for `compushady_device_create_sampler2`. Address modes: 0 Wrap,
/// 1 Mirror, 2 Clamp, 3 Border. Filters: 0 Point, 1 Linear. `anisotropy` 0 or 1 is off.
/// `compare` (a COMPARE_* value) applies when `compare_enable` is non-zero. `border`:
/// 0 transparent black, 1 opaque black, 2 opaque white.
#[repr(C)]
pub struct CompushadySamplerDesc {
    pub address_mode_u: u32,
    pub address_mode_v: u32,
    pub address_mode_w: u32,
    pub filter_min: u32,
    pub filter_mag: u32,
    pub filter_mip: u32,
    pub anisotropy: u32,
    pub compare_enable: u32,
    pub compare: u32,
    pub lod_min: f32,
    pub lod_max: f32,
    pub border: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_sampler2(device: *const CompushadyDevice, desc: *const CompushadySamplerDesc, sampler: *mut *mut CompushadySampler) -> i32 {
    unsafe { compushady_device_create_sampler3(device, desc, 0, sampler) }
}

/// Bit of the `flags` of `compushady_device_create_sampler3`: the sampler reads subsampled
/// textures (`COMPUSHADY_RESOURCE_SUBSAMPLED`) and only those: both filters alike, `filter_mip`
/// Point, Clamp or Border addressing, no anisotropy, no comparison.
/// `COMPUSHADY_ERROR_UNSUPPORTED` without `compushady_device_has_density_map`.
pub const COMPUSHADY_SAMPLER_SUBSAMPLED: u32 = 1;

/// `compushady_device_create_sampler2` with `flags` (`COMPUSHADY_SAMPLER_*`; 0: the same
/// call). Unknown bits are a value error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_sampler3(device: *const CompushadyDevice, desc: *const CompushadySamplerDesc, flags: u32, sampler: *mut *mut CompushadySampler) -> i32 {
    guard(|| {
        if flags & !COMPUSHADY_SAMPLER_SUBSAMPLED != 0 {
            return Err(value_error(format!("invalid sampler flags {flags:#x}")));
        }
        let d = unsafe { obj(device)? };
        let s = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL sampler description".into()))?;
        let address = |m: u32| match m {
            0 => Ok(cs::AddressMode::Wrap),
            1 => Ok(cs::AddressMode::Mirror),
            2 => Ok(cs::AddressMode::Clamp),
            3 => Ok(cs::AddressMode::Border),
            _ => Err(fail(cs::Error::Sampler(format!("invalid address mode {m}")))),
        };
        let filter = |f: u32| match f {
            0 => Ok(cs::Filter::Point),
            1 => Ok(cs::Filter::Linear),
            _ => Err(fail(cs::Error::Sampler(format!("invalid filter {f}")))),
        };
        let border = match s.border {
            0 => cs::BorderColor::TransparentBlack,
            1 => cs::BorderColor::OpaqueBlack,
            2 => cs::BorderColor::OpaqueWhite,
            v => return Err(fail(cs::Error::Sampler(format!("invalid border colour {v}")))),
        };
        let desc = cs::SamplerDesc {
            address_mode_u: address(s.address_mode_u)?,
            address_mode_v: address(s.address_mode_v)?,
            address_mode_w: address(s.address_mode_w)?,
            filter_min: filter(s.filter_min)?,
            filter_mag: filter(s.filter_mag)?,
            filter_mip: filter(s.filter_mip)?,
            anisotropy: s.anisotropy,
            compare: if s.compare_enable != 0 { Some(compare_op(s.compare)?) } else { None },
            lod_min: s.lod_min,
            lod_max: s.lod_max,
            border,
            subsampled: flags & COMPUSHADY_SAMPLER_SUBSAMPLED != 0,
        };
        let r = d.0.create_sampler(desc).check()?;
        unsafe { out(sampler, CompushadySampler(r)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_sampler(
    device: *const CompushadyDevice,
    address_mode_u: u32,
    address_mode_v: u32,
    address_mode_w: u32,
    filter_min: u32,
    filter_mag: u32,
    sampler: *mut *mut CompushadySampler,
) -> i32 {
    let desc = CompushadySamplerDesc {
        address_mode_u,
        address_mode_v,
        address_mode_w,
        filter_min,
        filter_mag,
        filter_mip: 0,
        anisotropy: 0,
        compare_enable: 0,
        compare: 0,
        lod_min: 0.0,
        lod_max: f32::MAX,
        border: 0,
    };
    unsafe { compushady_device_create_sampler2(device, &desc, sampler) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_sampler_free(sampler: *mut CompushadySampler) {
    unsafe { free(sampler) }
}

// ---------------------------------------------------------------------------------------------
// Compute

pub struct CompushadyCompute(cs::Compute);

unsafe fn handles<'a, T>(p: *const *const T, n: u32) -> Result<Vec<&'a T>, i32> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if p.is_null() {
        return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL array".into()));
    }
    unsafe { slice::from_raw_parts(p, n as usize) }.iter().map(|h| unsafe { obj(*h) }).collect()
}

/// Create a compute pipeline. `binary_type` is the blob's `ShaderBinaryType`; `entry_point` may
/// be NULL (taken from the blob); `workgroup_size` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_compute(
    device: *const CompushadyDevice,
    code: *const u8,
    code_len: usize,
    binary_type: u32,
    entry_point: *const c_char,
    workgroup_size: *const u32,
    cbv: *const *const CompushadyResource,
    cbv_count: u32,
    srv: *const *const CompushadyResource,
    srv_count: u32,
    uav: *const *const CompushadyResource,
    uav_count: u32,
    samplers: *const *const CompushadySampler,
    samplers_count: u32,
    push_size: u32,
    bindless: u32,
    descriptor_heap: *const CompushadyDescriptorHeap,
    compute: *mut *mut CompushadyCompute,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let binary_type = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let entry_point = if entry_point.is_null() { None } else { Some(unsafe { str_arg(entry_point)? }.to_string()) };
        let workgroup_size = if workgroup_size.is_null() {
            [0; 3]
        } else {
            let w = unsafe { slice::from_raw_parts(workgroup_size, 3) };
            [w[0], w[1], w[2]]
        };
        let blob = cs::ShaderBlob { binary_type, code: unsafe { bytes_arg(code, code_len) }.to_vec(), entry_point, workgroup_size };
        let cbv: Vec<&cs::Resource> = unsafe { handles(cbv, cbv_count)? }.into_iter().map(|r| &r.0).collect();
        let srv: Vec<&cs::Resource> = unsafe { handles(srv, srv_count)? }.into_iter().map(|r| &r.0).collect();
        let uav: Vec<&cs::Resource> = unsafe { handles(uav, uav_count)? }.into_iter().map(|r| &r.0).collect();
        let samplers: Vec<&cs::Sampler> = unsafe { handles(samplers, samplers_count)? }.into_iter().map(|s| &s.0).collect();
        let c = d
            .0
            .create_compute(&blob, cs::ComputeDesc { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size, bindless, heap: unsafe { descriptor_heap_arg(descriptor_heap)? }, ..Default::default() })
            .check()?;
        unsafe { out(compute, CompushadyCompute(c)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compute_free(compute: *mut CompushadyCompute) {
    unsafe { free(compute) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compute_dispatch(compute: *const CompushadyCompute, x: u32, y: u32, z: u32, push: *const u8, push_len: usize) -> i32 {
    guard(|| unsafe { obj(compute)? }.0.dispatch(x, y, z, unsafe { bytes_arg(push, push_len) }).check())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compute_dispatch_indirect(compute: *const CompushadyCompute, args: *const CompushadyResource, offset: u64, push: *const u8, push_len: usize) -> i32 {
    guard(|| {
        let (c, a) = unsafe { (obj(compute)?, obj(args)?) };
        c.0.dispatch_indirect(&a.0, offset, unsafe { bytes_arg(push, push_len) }).check()
    })
}

/// Rebind slot `index` of `class` (0 = CBV, 1 = SRV, 2 = UAV).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compute_bind(compute: *const CompushadyCompute, class: u32, index: u32, resource: *const CompushadyResource) -> i32 {
    guard(|| {
        let (c, r) = unsafe { (obj(compute)?, obj(resource)?) };
        match class {
            0 => c.0.bind_cbv(index, &r.0),
            1 => c.0.bind_srv(index, &r.0),
            2 => c.0.bind_uav(index, &r.0),
            _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid binding class {class}"))),
        }
        .check()
    })
}

/// The struct at `p` (NULL: `None`) whose first field, `struct_size`, says how big the caller's
/// version is: smaller than this library's `T` is `COMPUSHADY_ERROR_VALUE`, bigger is read up to
/// `T`'s fields (a later version's extra fields are not seen).
unsafe fn sized<'a, T>(p: *const T, what: &str) -> Result<Option<&'a T>, i32> {
    if p.is_null() {
        return Ok(None);
    }
    let size = unsafe { *(p as *const usize) };
    if size < std::mem::size_of::<T>() {
        return Err(value_error(format!("{what}.struct_size is {size}, less than the {} bytes of this version", std::mem::size_of::<T>())));
    }
    Ok(Some(unsafe { &*p }))
}

/// Dynamic constant buffer window sizes (`dynamic_cbv` of the descs).
unsafe fn dynamic_cbv_arg<'a>(p: *const u32, count: u32) -> Result<&'a [u32], i32> {
    unsafe { array_arg(p, count, "dynamic_cbv") }
}

/// What `compushady_device_create_compute2` takes after the shader. Set `struct_size` to
/// `sizeof(CompushadyComputeDesc)`; a zeroed desc (with `struct_size`) is a pipeline with no
/// bindings.
#[repr(C)]
pub struct CompushadyComputeDesc {
    pub struct_size: usize,
    pub cbv: *const *const CompushadyResource,
    pub cbv_count: u32,
    pub srv: *const *const CompushadyResource,
    pub srv_count: u32,
    pub uav: *const *const CompushadyResource,
    pub uav_count: u32,
    pub samplers: *const *const CompushadySampler,
    pub samplers_count: u32,
    pub push_size: u32,
    /// Bindless slots per class (0: not bindless).
    pub bindless: u32,
    /// Read every resource from this descriptor heap (NULL: none).
    pub heap: *const CompushadyDescriptorHeap,
    /// Window sizes in bytes of the dynamic constant buffers, CBV slots `0..dynamic_cbv_count`
    /// (`ComputeDesc::dynamic_cbv`); their offsets come from
    /// `compushady_command_list_set_dynamic_offsets`.
    pub dynamic_cbv: *const u32,
    pub dynamic_cbv_count: u32,
}

/// `compushady_device_create_compute` with its bindings in a size-prefixed `desc` (NULL: no
/// bindings), which also takes dynamic constant buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_compute2(
    device: *const CompushadyDevice,
    code: *const u8,
    code_len: usize,
    binary_type: u32,
    entry_point: *const c_char,
    workgroup_size: *const u32,
    desc: *const CompushadyComputeDesc,
    compute: *mut *mut CompushadyCompute,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let blob = unsafe { blob_with_size(code, code_len, binary_type, entry_point, workgroup_size)? };
        let x = unsafe { sized(desc, "CompushadyComputeDesc")? };
        let c = match x {
            None => d.0.create_compute(&blob, cs::ComputeDesc::default()),
            Some(x) => {
                let cbv: Vec<&cs::Resource> = unsafe { handles(x.cbv, x.cbv_count)? }.into_iter().map(|r| &r.0).collect();
                let srv: Vec<&cs::Resource> = unsafe { handles(x.srv, x.srv_count)? }.into_iter().map(|r| &r.0).collect();
                let uav: Vec<&cs::Resource> = unsafe { handles(x.uav, x.uav_count)? }.into_iter().map(|r| &r.0).collect();
                let samplers: Vec<&cs::Sampler> = unsafe { handles(x.samplers, x.samplers_count)? }.into_iter().map(|s| &s.0).collect();
                let desc = cs::ComputeDesc {
                    cbv: &cbv,
                    srv: &srv,
                    uav: &uav,
                    samplers: &samplers,
                    push_size: x.push_size,
                    bindless: x.bindless,
                    heap: unsafe { descriptor_heap_arg(x.heap)? },
                    dynamic_cbv: unsafe { dynamic_cbv_arg(x.dynamic_cbv, x.dynamic_cbv_count)? },
                    ..Default::default()
                };
                d.0.create_compute(&blob, desc)
            }
        }
        .check()?;
        unsafe { out(compute, CompushadyCompute(c)) }
    })
}

// ---------------------------------------------------------------------------------------------
// Shader compilers

pub struct CompushadyShader {
    blob: cs::ShaderBlob,
    entry: CString,
}

unsafe fn shader_out(shader: *mut *mut CompushadyShader, r: cs::Result<cs::ShaderBlob>) -> Result<(), i32> {
    let blob = r.map_err(fail_shader)?;
    let entry = CString::new(blob.entry_point.clone().unwrap_or_default()).unwrap_or_default();
    unsafe { out(shader, CompushadyShader { blob, entry }) }
}

#[repr(C)]
pub struct CompushadyDefine {
    pub name: *const c_char,
    /// NULL or "": `-D NAME`.
    pub value: *const c_char,
}

#[repr(C)]
pub struct CompushadyIncludeFile {
    pub path: *const c_char,
    pub text: *const c_char,
}

/// The text of the include at `path` (NUL terminated), or NULL if there is none. Called on the
/// compiling thread; the text is copied, then passed to the `CompushadyIncludeFree` (if any).
pub type CompushadyIncludeCallback = Option<unsafe extern "C" fn(path: *const c_char, user: *mut c_void) -> *const c_char>;
/// Releases a non-NULL text returned by the `CompushadyIncludeCallback`, once, after copying it.
pub type CompushadyIncludeFree = Option<unsafe extern "C" fn(text: *const c_char, user: *mut c_void)>;

/// Options of an HLSL compile. A zeroed struct is the default compile. Includes are looked up in
/// `include_files`, then through `include_callback`, then in `include_dirs` in order.
#[repr(C)]
pub struct CompushadyCompileOptions {
    pub defines: *const CompushadyDefine,
    pub defines_count: u32,
    pub include_dirs: *const *const c_char,
    pub include_dirs_count: u32,
    pub include_files: *const CompushadyIncludeFile,
    pub include_files_count: u32,
    pub include_callback: CompushadyIncludeCallback,
    pub include_free: CompushadyIncludeFree,
    pub include_user: *mut c_void,
    /// NULL: "<source>".
    pub name: *const c_char,
    /// 0: DXC's default.
    pub hlsl_version: u32,
    pub enable_16bit_types: u32,
    /// 0 = default (O3), 1 = O0, 2 = O1, 3 = O2, 4 = O3.
    pub optimization: u32,
    pub debug_info: u32,
    pub warnings_as_errors: u32,
    pub row_major: u32,
    /// 0 = automatic, 1 = Vulkan 1.1, 2 = Vulkan 1.2, 3 = Vulkan 1.3.
    pub spirv_env: u32,
}

impl CompushadyCompileOptions {
    #[cfg(test)]
    fn zeroed() -> Self {
        // SAFETY: every field is an integer, a raw pointer or an Option of a function pointer;
        // all-zero is 0 / NULL / None.
        unsafe { std::mem::zeroed() }
    }
}

/// The include sources of a CompushadyCompileOptions, tried in order: files, callback, directories.
struct CIncludes {
    files: cs::shaders::IncludeMap,
    callback: CompushadyIncludeCallback,
    free: CompushadyIncludeFree,
    user: *mut c_void,
    dirs: Vec<cs::shaders::IncludeDir>,
}

// The callback is the caller's; compiles call it on the calling thread only.
unsafe impl Send for CIncludes {}
unsafe impl Sync for CIncludes {}

impl IncludeResolver for CIncludes {
    fn resolve(&self, path: &str) -> Option<String> {
        if let Some(text) = self.files.resolve(path) {
            return Some(text);
        }
        if let (Some(callback), Ok(c_path)) = (self.callback, CString::new(path)) {
            let text = unsafe { callback(c_path.as_ptr(), self.user) };
            if !text.is_null() {
                // Text that isn't UTF-8 is refused like every other C string: the compile then
                // fails at the include with a message saying so (as IncludeDir does for files).
                let owned = match unsafe { CStr::from_ptr(text) }.to_str() {
                    Ok(text) => text.to_owned(),
                    Err(_) => format!("#error \"{} is not valid UTF-8 (include callback)\"\n", path.replace('"', "'")),
                };
                if let Some(free) = self.free {
                    unsafe { free(text, self.user) };
                }
                return Some(owned);
            }
        }
        self.dirs.iter().find_map(|d| d.resolve(path))
    }
}

/// `CompileOptions` from the C struct (NULL = the defaults).
unsafe fn compile_options(c: *const CompushadyCompileOptions) -> Result<cs::shaders::CompileOptions, i32> {
    use cs::shaders::{CompileOptions, Optimization, SpirvEnv};
    let Some(c) = (unsafe { c.as_ref() }) else { return Ok(CompileOptions::default()) };
    let mut o = CompileOptions::default();
    for d in unsafe { array_arg(c.defines, c.defines_count, "defines")? } {
        let name = unsafe { str_arg(d.name)? }.to_string();
        let value = if d.value.is_null() { String::new() } else { unsafe { str_arg(d.value)? }.to_string() };
        o.defines.push((name, value));
    }
    let mut files = Vec::new();
    for f in unsafe { array_arg(c.include_files, c.include_files_count, "include_files")? } {
        files.push((unsafe { str_arg(f.path)? }.to_string(), unsafe { str_arg(f.text)? }.to_string()));
    }
    let mut dirs = Vec::new();
    for d in unsafe { names(c.include_dirs, c.include_dirs_count)? } {
        let d = d.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL include directory".into()))?;
        dirs.push(cs::shaders::IncludeDir::new(d));
    }
    if !files.is_empty() || !dirs.is_empty() || c.include_callback.is_some() {
        o.includes = Some(std::sync::Arc::new(CIncludes {
            files: cs::shaders::IncludeMap::new(files),
            callback: c.include_callback,
            free: c.include_free,
            user: c.include_user,
            dirs,
        }));
    }
    if !c.name.is_null() {
        o.name = Some(unsafe { str_arg(c.name)? }.to_string());
    }
    o.hlsl_version = c.hlsl_version;
    o.enable_16bit_types = c.enable_16bit_types != 0;
    o.optimization = match c.optimization {
        0 | 4 => Optimization::O3,
        1 => Optimization::O0,
        2 => Optimization::O1,
        3 => Optimization::O2,
        v => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid optimization level {v}"))),
    };
    o.debug_info = c.debug_info != 0;
    o.warnings_as_errors = c.warnings_as_errors != 0;
    o.row_major = c.row_major != 0;
    o.spirv_env = match c.spirv_env {
        0 => None,
        1 => Some(SpirvEnv::Vulkan1_1),
        2 => Some(SpirvEnv::Vulkan1_2),
        3 => Some(SpirvEnv::Vulkan1_3),
        v => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid SPIR-V target {v}"))),
    };
    Ok(o)
}

/// Compile HLSL (DXC) for `binary_type`. `target` is a profile such as "cs_6_0".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compile_hlsl(source: *const c_char, entry_point: *const c_char, target: *const c_char, binary_type: u32, shader: *mut *mut CompushadyShader) -> i32 {
    unsafe { compushady_compile_hlsl_with(source, entry_point, target, binary_type, ptr::null(), shader) }
}

/// `compushady_compile_hlsl` with compile options (`options` may be NULL: the defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compile_hlsl_with(
    source: *const c_char,
    entry_point: *const c_char,
    target: *const c_char,
    binary_type: u32,
    options: *const CompushadyCompileOptions,
    shader: *mut *mut CompushadyShader,
) -> i32 {
    guard(|| {
        let t = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let (s, e, tg) = unsafe { (str_arg(source)?, str_arg(entry_point)?, str_arg(target)?) };
        let o = unsafe { compile_options(options)? };
        unsafe { shader_out(shader, cs::shaders::compile_hlsl_with(s, e, tg, &o, t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compile_wgsl(source: *const c_char, entry_point: *const c_char, binary_type: u32, shader: *mut *mut CompushadyShader) -> i32 {
    guard(|| {
        let t = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        unsafe { shader_out(shader, cs::shaders::compile_wgsl(s, e, t)) }
    })
}

/// `compushady_compile_wgsl` of a source with `override` declarations, each given its value
/// now: `count` of them, `names[i]` (the override's name, or the decimal number of its `@id`)
/// taking `values[i]`, the others their defaults. An override left without a value, a name
/// the shader does not declare or a value its type cannot hold is `COMPUSHADY_ERROR_SHADER`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compile_wgsl_overrides(
    source: *const c_char,
    entry_point: *const c_char,
    binary_type: u32,
    names: *const *const c_char,
    values: *const f64,
    count: u32,
    shader: *mut *mut CompushadyShader,
) -> i32 {
    guard(|| {
        let t = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        let (names, values) = unsafe { (array_arg(names, count, "override names")?, array_arg(values, count, "override values")?) };
        let overrides = names.iter().zip(values).map(|(n, v)| Ok((unsafe { str_arg(*n)? }, *v))).collect::<Result<Vec<_>, i32>>()?;
        let blob = cs::shaders::wgsl_overrides(s, e, cs::shaders::WgslOptions::default(), &overrides).and_then(|shader| shader.compile(t)).map(|blob| (*blob).clone());
        unsafe { shader_out(shader, blob) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compile_glsl(source: *const c_char, entry_point: *const c_char, binary_type: u32, shader: *mut *mut CompushadyShader) -> i32 {
    guard(|| {
        let t = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        unsafe { shader_out(shader, cs::shaders::compile_glsl(s, e, t)) }
    })
}

/// Access a compiled shader: code bytes, binary type, entry point and workgroup size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_info(
    shader: *const CompushadyShader,
    code: *mut *const u8,
    code_len: *mut usize,
    binary_type: *mut u32,
    entry_point: *mut *const c_char,
    workgroup_size: *mut u32,
) -> i32 {
    guard(|| {
        let s = unsafe { obj(shader)? };
        unsafe {
            if let Some(c) = code.as_mut() {
                *c = s.blob.code.as_ptr();
            }
            if let Some(l) = code_len.as_mut() {
                *l = s.blob.code.len();
            }
            if let Some(b) = binary_type.as_mut() {
                *b = s.blob.binary_type as u32;
            }
            if let Some(e) = entry_point.as_mut() {
                *e = if s.blob.entry_point.is_some() { s.entry.as_ptr() } else { ptr::null() };
            }
            if !workgroup_size.is_null() {
                slice::from_raw_parts_mut(workgroup_size, 3).copy_from_slice(&s.blob.workgroup_size);
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_free(shader: *mut CompushadyShader) {
    unsafe { free(shader) }
}

// ---------------------------------------------------------------------------------------------
// Swapchains

pub struct CompushadySwapchain(cs::Swapchain);

pub const CS_WINDOW_WIN32: u32 = 1;
pub const CS_WINDOW_XLIB: u32 = 2;
pub const CS_WINDOW_WAYLAND: u32 = 3;
pub const CS_WINDOW_ANDROID: u32 = 4;
pub const CS_WINDOW_XCB: u32 = 5;
/// Straight to a display through DRM/KMS (Linux, no X11/Wayland): `display` = the DRM card fd,
/// or -1 for the first card with a connected output; `window` = plane (0: primary).
pub const CS_WINDOW_DRM: u32 = 6;
/// macOS/iOS: `window` = an NSView/UIView or a CAMetalLayer.
pub const CS_WINDOW_APPKIT: u32 = 7;

/// The raw handles of a `CS_WINDOW_*` kind and its two values.
fn window_handles(kind: u32, display: usize, window: usize) -> Result<(cs::raw_window_handle::RawDisplayHandle, cs::raw_window_handle::RawWindowHandle), i32> {
    use std::num::{NonZeroIsize, NonZeroU32};
    use std::ptr::NonNull;

    use cs::raw_window_handle::*;
    let invalid = |what: &str| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid {what} handle"));
    let ptr = |v: usize, what: &str| NonNull::new(v as *mut c_void).ok_or_else(|| invalid(what));
    Ok(match kind {
        CS_WINDOW_WIN32 => (
            RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
            RawWindowHandle::Win32(Win32WindowHandle::new(NonZeroIsize::new(window as isize).ok_or_else(|| invalid("window"))?)),
        ),
        CS_WINDOW_XLIB => (
            RawDisplayHandle::Xlib(XlibDisplayHandle::new(Some(ptr(display, "display")?), 0)),
            RawWindowHandle::Xlib(XlibWindowHandle::new(window as _)),
        ),
        CS_WINDOW_XCB => (
            RawDisplayHandle::Xcb(XcbDisplayHandle::new(Some(ptr(display, "display")?), 0)),
            RawWindowHandle::Xcb(XcbWindowHandle::new(NonZeroU32::new(window as u32).ok_or_else(|| invalid("window"))?)),
        ),
        CS_WINDOW_WAYLAND => (
            RawDisplayHandle::Wayland(WaylandDisplayHandle::new(ptr(display, "display")?)),
            RawWindowHandle::Wayland(WaylandWindowHandle::new(ptr(window, "surface")?)),
        ),
        CS_WINDOW_DRM => (
            RawDisplayHandle::Drm(DrmDisplayHandle::new(display as isize as i32)),
            RawWindowHandle::Drm(DrmWindowHandle::new(window as u32)),
        ),
        CS_WINDOW_APPKIT => (
            RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
            RawWindowHandle::AppKit(AppKitWindowHandle::new(ptr(window, "view")?)),
        ),
        CS_WINDOW_ANDROID => (
            RawDisplayHandle::Android(AndroidDisplayHandle::new()),
            RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(ptr(window, "window")?)),
        ),
        _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("unknown window kind {kind}"))),
    })
}

/// 0: not given (SDR, with the legacy D3D12 exceptions), 1 sRGB, 2 scRGB linear, 3 HDR10 PQ.
fn color_space_arg(value: u32) -> Result<Option<cs::ColorSpace>, i32> {
    Ok(match value {
        0 => None,
        1 => Some(cs::ColorSpace::Srgb),
        2 => Some(cs::ColorSpace::ScRgbLinear),
        3 => Some(cs::ColorSpace::Hdr10Pq),
        v => return Err(value_error(format!("unknown colour space {v}"))),
    })
}

fn color_space_code(space: cs::ColorSpace) -> u32 {
    match space {
        cs::ColorSpace::Srgb => 1,
        cs::ColorSpace::ScRgbLinear => 2,
        cs::ColorSpace::Hdr10Pq => 3,
    }
}

/// 0 vsync, 1 immediate, 2 mailbox.
fn present_mode_arg(value: u32) -> Result<cs::PresentMode, i32> {
    Ok(match value {
        0 => cs::PresentMode::Vsync,
        1 => cs::PresentMode::Immediate,
        2 => cs::PresentMode::Mailbox,
        v => return Err(value_error(format!("unknown present mode {v}"))),
    })
}

fn present_mode_code(mode: cs::PresentMode) -> u32 {
    match mode {
        cs::PresentMode::Vsync => 0,
        cs::PresentMode::Immediate => 1,
        cs::PresentMode::Mailbox => 2,
    }
}

/// Create a swapchain for a native window.
///
/// `kind` and handles: WIN32 (`window` = HWND), XLIB (`display` = Display*, `window` = Window),
/// XCB (`display` = xcb_connection_t*, `window` = xcb_window_t), WAYLAND (`display` =
/// wl_display*, `window` = wl_surface*), ANDROID (`window` = ANativeWindow*).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_swapchain(
    device: *const CompushadyDevice,
    kind: u32,
    display: usize,
    window: usize,
    format: u32,
    num_buffers: u32,
    width: u32,
    height: u32,
    swapchain: *mut *mut CompushadySwapchain,
) -> i32 {
    unsafe { compushady_device_create_swapchain2(device, kind, display, window, format, num_buffers, width, height, 0, swapchain) }
}

/// `compushady_device_create_swapchain` with a colour space: 0 not given, 1 sRGB, 2 scRGB
/// linear (`R16G16B16A16_FLOAT`), 3 HDR10 PQ (`R10G10B10A2_UNORM`). A given colour space takes
/// exactly `format`: a pair `compushady_device_surface_formats` does not list is
/// COMPUSHADY_ERROR_UNSUPPORTED.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_swapchain2(
    device: *const CompushadyDevice,
    kind: u32,
    display: usize,
    window: usize,
    format: u32,
    num_buffers: u32,
    width: u32,
    height: u32,
    color_space: u32,
    swapchain: *mut *mut CompushadySwapchain,
) -> i32 {
    unsafe { compushady_device_create_swapchain3(device, kind, display, window, format, num_buffers, width, height, color_space, 0, swapchain) }
}

/// `compushady_device_create_swapchain2` with a present mode: 0 vsync (what the older entries
/// give), 1 immediate (no wait, may tear), 2 mailbox (no wait, the newest frame at each
/// refresh). A mode `compushady_device_surface_present_modes` does not list is
/// COMPUSHADY_ERROR_UNSUPPORTED. The mode is fixed for the life of the swapchain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_swapchain3(
    device: *const CompushadyDevice,
    kind: u32,
    display: usize,
    window: usize,
    format: u32,
    num_buffers: u32,
    width: u32,
    height: u32,
    color_space: u32,
    present_mode: u32,
    swapchain: *mut *mut CompushadySwapchain,
) -> i32 {
    unsafe { compushady_device_create_swapchain4(device, kind, display, window, format, num_buffers, width, height, color_space, present_mode, 0, swapchain) }
}

/// `compushady_device_create_swapchain3` with frame pacing: `frame_latency` 1 to 16 is how many
/// presented frames may still be on their way to the display when
/// `compushady_swapchain_wait_frame` returns; 0 is no pacing. COMPUSHADY_ERROR_UNSUPPORTED
/// without `compushady_device_has_frame_pacing`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_swapchain4(
    device: *const CompushadyDevice,
    kind: u32,
    display: usize,
    window: usize,
    format: u32,
    num_buffers: u32,
    width: u32,
    height: u32,
    color_space: u32,
    present_mode: u32,
    frame_latency: u32,
    swapchain: *mut *mut CompushadySwapchain,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let (display, window) = window_handles(kind, display, window)?;
        let desc = cs::SwapchainDesc { format: cs::Format(format), num_buffers, width, height, color_space: color_space_arg(color_space)?, present_mode: present_mode_arg(present_mode)?, frame_latency: (frame_latency != 0).then_some(frame_latency) };
        // SAFETY: the caller guarantees the handles outlive the swapchain.
        let s = unsafe { d.0.create_swapchain(display, window, desc) }.check()?;
        unsafe { out(swapchain, CompushadySwapchain(s)) }
    })
}

/// Wait, for at most `timeout_ns` nanoseconds, until the swapchain wants the next frame: call it
/// once a frame, before reading the input. `*ready` is 0 when the time passed first.
/// COMPUSHADY_ERROR_VALUE for a swapchain created without a frame latency.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_wait_frame(swapchain: *const CompushadySwapchain, timeout_ns: u64, ready: *mut u32) -> i32 {
    guard(|| {
        let s = unsafe { obj(swapchain)? };
        let ready = unsafe { ready.as_mut() }.ok_or_else(|| value_error("unexpected NULL output pointer".into()))?;
        *ready = s.0.wait_frame(std::time::Duration::from_nanos(timeout_ns)).check()? as u32;
        Ok(())
    })
}

/// 1 when swapchains can pace frames (`Capabilities::frame_pacing`): D3D12, Vulkan with
/// `VK_KHR_present_wait`, and Metal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_frame_pacing(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().frame_pacing) as u32
}

/// Writes `modes` (which may be NULL) as present mode codes, at most `capacity` of them, and
/// how many there are to `count`.
pub(crate) unsafe fn put_present_modes(listed: &[cs::PresentMode], modes: *mut u32, capacity: usize, count: *mut usize) -> Result<(), i32> {
    let count = unsafe { count.as_mut() }.ok_or_else(|| value_error("unexpected NULL output pointer".into()))?;
    *count = listed.len();
    if !modes.is_null() {
        for (i, mode) in listed.iter().take(capacity).enumerate() {
            unsafe { *modes.add(i) = present_mode_code(*mode) };
        }
    }
    Ok(())
}

/// The present modes (0 vsync, 1 immediate, 2 mailbox) a swapchain on this window can be
/// created with. Writes at most `capacity` entries to `modes` (which may be NULL) and the
/// number there are to `count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_surface_present_modes(device: *const CompushadyDevice, kind: u32, display: usize, window: usize, modes: *mut u32, capacity: usize, count: *mut usize) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let (display, window) = window_handles(kind, display, window)?;
        // SAFETY: the caller guarantees the handles are valid.
        let listed = unsafe { d.0.surface_present_modes(display, window) }.check()?;
        unsafe { put_present_modes(&listed, modes, capacity, count) }
    })
}

/// The present mode (0 vsync, 1 immediate, 2 mailbox) the swapchain was created with.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_present_mode(swapchain: *const CompushadySwapchain, present_mode: *mut u32) -> i32 {
    guard(|| {
        let s = unsafe { obj(swapchain)? };
        let mode = unsafe { present_mode.as_mut() }.ok_or_else(|| value_error("unexpected NULL output pointer".into()))?;
        *mode = present_mode_code(s.0.present_mode());
        Ok(())
    })
}

/// A (format, colour space) pair of `compushady_device_surface_formats`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadySurfaceFormat {
    pub format: u32,
    /// 1 sRGB, 2 scRGB linear, 3 HDR10 PQ.
    pub color_space: u32,
}

/// The pairs a swapchain on this window can be created with now. Writes at most `capacity`
/// entries to `formats` (which may be NULL) and the number there are to `count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_surface_formats(device: *const CompushadyDevice, kind: u32, display: usize, window: usize, formats: *mut CompushadySurfaceFormat, capacity: usize, count: *mut usize) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let count = unsafe { count.as_mut() }.ok_or_else(|| value_error("unexpected NULL output pointer".into()))?;
        let (display, window) = window_handles(kind, display, window)?;
        // SAFETY: the caller guarantees the handles are valid.
        let pairs = unsafe { d.0.surface_formats(display, window) }.check()?;
        *count = pairs.len();
        if !formats.is_null() {
            for (i, (format, space)) in pairs.iter().take(capacity).enumerate() {
                unsafe { *formats.add(i) = CompushadySurfaceFormat { format: format.0, color_space: color_space_code(*space) } };
            }
        }
        Ok(())
    })
}

/// The format and the colour space (1 sRGB, 2 scRGB linear, 3 HDR10 PQ) of the swapchain
/// images; either pointer may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_format(swapchain: *const CompushadySwapchain, format: *mut u32, color_space: *mut u32) -> i32 {
    guard(|| {
        let s = unsafe { obj(swapchain)? };
        unsafe {
            if let Some(f) = format.as_mut() {
                *f = s.0.format().0;
            }
            if let Some(c) = color_space.as_mut() {
                *c = color_space_code(s.0.color_space());
            }
        }
        Ok(())
    })
}

/// The display a swapchain's window is on now. Luminances are in nits; a negative value is
/// one the system does not report.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadyDisplayInfo {
    /// Not 0: the display is in an HDR mode.
    pub hdr: u32,
    pub max_luminance: f32,
    pub max_full_frame_luminance: f32,
    pub min_luminance: f32,
    /// Nits of SDR white.
    pub sdr_white: f32,
    /// macOS: how many times brighter than SDR white the display shows now.
    pub edr_headroom: f32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_display_info(swapchain: *const CompushadySwapchain, info: *mut CompushadyDisplayInfo) -> i32 {
    guard(|| {
        let s = unsafe { obj(swapchain)? };
        let info = unsafe { info.as_mut() }.ok_or_else(|| value_error("unexpected NULL output pointer".into()))?;
        *info = display_info_c(s.0.display_info());
        Ok(())
    })
}

fn display_info_c(i: cs::DisplayInfo) -> CompushadyDisplayInfo {
    CompushadyDisplayInfo {
        hdr: i.hdr as u32,
        max_luminance: i.max_luminance.unwrap_or(-1.0),
        max_full_frame_luminance: i.max_full_frame_luminance.unwrap_or(-1.0),
        min_luminance: i.min_luminance.unwrap_or(-1.0),
        sdr_white: i.sdr_white.unwrap_or(-1.0),
        edr_headroom: i.edr_headroom.unwrap_or(-1.0),
    }
}

fn hdr_metadata_rust(m: &CompushadyHdrMetadata) -> cs::HdrMetadata {
    cs::HdrMetadata {
        red: m.red,
        green: m.green,
        blue: m.blue,
        white: m.white,
        max_mastering_luminance: m.max_mastering_luminance,
        min_mastering_luminance: m.min_mastering_luminance,
        max_content_light_level: m.max_content_light_level,
        max_frame_average_light_level: m.max_frame_average_light_level,
    }
}

/// The mastering display (CIE xy chromaticities, luminances in nits) and the content light
/// levels (nits) of an HDR swapchain.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadyHdrMetadata {
    pub red: [f32; 2],
    pub green: [f32; 2],
    pub blue: [f32; 2],
    pub white: [f32; 2],
    pub max_mastering_luminance: f32,
    pub min_mastering_luminance: f32,
    pub max_content_light_level: f32,
    pub max_frame_average_light_level: f32,
}

/// Describe the content of an HDR swapchain to the display.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_set_hdr_metadata(swapchain: *const CompushadySwapchain, metadata: *const CompushadyHdrMetadata) -> i32 {
    guard(|| {
        let s = unsafe { obj(swapchain)? };
        let m = unsafe { metadata.as_ref() }.ok_or_else(|| value_error("NULL HDR metadata".into()))?;
        s.0.set_hdr_metadata(&hdr_metadata_rust(m)).check()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_size(swapchain: *const CompushadySwapchain, width: *mut u32, height: *mut u32) -> i32 {
    guard(|| {
        let s = unsafe { obj(swapchain)? };
        unsafe {
            if let Some(w) = width.as_mut() {
                *w = s.0.width();
            }
            if let Some(h) = height.as_mut() {
                *h = s.0.height();
            }
        }
        Ok(())
    })
}

/// Copy `texture` at (x, y) of the next image and present it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_present(swapchain: *const CompushadySwapchain, texture: *const CompushadyResource, x: u32, y: u32) -> i32 {
    guard(|| {
        let (s, t) = unsafe { (obj(swapchain)?, obj(texture)?) };
        s.0.present(&t.0, x, y).check()
    })
}

/// The swapchain image to draw the next frame into (`Swapchain::acquire`): a 2D texture of the
/// swapchain's size and format for main queue lists, presented by
/// `compushady_swapchain_present_acquired`. Each call gives a new handle (free it); handles of
/// the same image are the same texture (`compushady_resource_same`). Calling it again before
/// presenting gives the same texture. COMPUSHADY_ERROR_UNSUPPORTED where the swapchain cannot
/// (KMS, Vulkan without timeline semaphores).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_acquire(swapchain: *const CompushadySwapchain, texture: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let t = unsafe { obj(swapchain)? }.0.acquire().check()?;
        unsafe { out(texture, CompushadyResource(t)) }
    })
}

/// Present the image `compushady_swapchain_acquire` gave, once the work submitted so far is
/// done: no copy, no submission of its own. COMPUSHADY_ERROR_VALUE when none is acquired.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_present_acquired(swapchain: *const CompushadySwapchain) -> i32 {
    guard(|| unsafe { obj(swapchain)? }.0.present_acquired().check())
}

/// 1 in `*out_of_date` when the images no longer have the window's size: free the handles of
/// the acquired textures (and what was made for them) and acquire again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_out_of_date(swapchain: *const CompushadySwapchain, out_of_date: *mut u32) -> i32 {
    guard(|| {
        let v = unsafe { obj(swapchain)? }.0.out_of_date() as u32;
        if let Some(o) = unsafe { out_of_date.as_mut() } {
            *o = v;
        }
        Ok(())
    })
}

/// 1 in `*same` when `a` and `b` are handles of the same resource object (not merely of the
/// same memory, as a view is).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_same(a: *const CompushadyResource, b: *const CompushadyResource, same: *mut u32) -> i32 {
    guard(|| {
        let (a, b) = unsafe { (obj(a)?, obj(b)?) };
        let v = a.0.same(&b.0) as u32;
        if let Some(o) = unsafe { same.as_mut() } {
            *o = v;
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_swapchain_free(swapchain: *mut CompushadySwapchain) {
    unsafe { free(swapchain) }
}

/// A CAMetalLayer attached to an NSWindow's content view or to an NSView (the legacy
/// `compushady.backends.metal.create_metal_layer`). NULL on failure.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_metal_create_layer(window_or_view: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    match catch_unwind(AssertUnwindSafe(|| unsafe { cs::backend::metal::create_metal_layer(window_or_view) })) {
        Ok(p) => p,
        Err(_) => ptr::null_mut(),
    }
}

// ---------------------------------------------------------------------------------------------
// Asynchronous submission

/// Completion of queued GPU work (keeps what the work uses alive).
pub struct CompushadyFence(cs::Fence);

/// Queue a dispatch without waiting; `fence` receives its completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compute_dispatch_submit(compute: *const CompushadyCompute, x: u32, y: u32, z: u32, push: *const u8, push_len: usize, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let f = unsafe { obj(compute)? }.0.dispatch_submit(x, y, z, unsafe { bytes_arg(push, push_len) }).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Queue an indirect dispatch without waiting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_compute_dispatch_indirect_submit(
    compute: *const CompushadyCompute,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let (c, a) = unsafe { (obj(compute)?, obj(args)?) };
        let f = c.0.dispatch_indirect_submit(&a.0, offset, unsafe { bytes_arg(push, push_len) }).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Queue a GPU copy without waiting; `region` may be NULL (whole resource).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_copy_to_submit(src: *const CompushadyResource, dst: *const CompushadyResource, region: *const CompushadyCopyRegion, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let (s, d) = unsafe { (obj(src)?, obj(dst)?) };
        let r = copy_region(unsafe { region.as_ref() })?;
        let f = s.0.copy_to_submit(&d.0, &r).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// 1 when the work has completed, 0 otherwise (never blocks).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_fence_is_done(fence: *const CompushadyFence) -> u32 {
    unsafe { fence.as_ref() }.is_none_or(|f| f.0.is_done()) as u32
}

/// Block until the work has completed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_fence_wait(fence: *const CompushadyFence) -> i32 {
    guard(|| unsafe { obj(fence)? }.0.wait().check())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_fence_free(fence: *mut CompushadyFence) {
    unsafe { free(fence) }
}

// ---------------------------------------------------------------------------------------------
// Video encoding

pub struct CompushadyVideoEncoder(cs::VideoEncoder);

#[repr(C)]
pub struct CompushadyVideoEncoderDesc {
    /// 0 = H.264.
    pub codec: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate: u64,
    pub gop: u32,
}

/// Hands `bytes` to the caller as `*data`/`*size`; free them with `compushady_bytes_free`.
unsafe fn owned_bytes(bytes: Vec<u8>, data: *mut *mut u8, size: *mut usize) -> Result<(), i32> {
    if data.is_null() || size.is_null() {
        return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL output pointer".into()));
    }
    let boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    unsafe {
        *data = Box::into_raw(boxed) as *mut u8;
        *size = len;
    }
    Ok(())
}

/// Release bytes returned by this library (`data` and `size` as it returned them).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_bytes_free(data: *mut u8, size: usize) {
    if !data.is_null() {
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data, size)) });
    }
}

/// An H.264 encoder of NV12 pictures of `desc->width` x `desc->height` (even). UNSUPPORTED where
/// the device has no encoder (Vulkan needs video enabled: COMPUSHADY_VIDEO=1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_video_encoder(device: *const CompushadyDevice, desc: *const CompushadyVideoEncoderDesc, encoder: *mut *mut CompushadyVideoEncoder) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let c = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL video encoder desc".into()))?;
        if c.codec != 0 {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("unknown video codec {}", c.codec)));
        }
        let desc = cs::VideoEncoderDesc { codec: cs::VideoCodec::H264, width: c.width, height: c.height, fps: c.fps, bitrate: c.bitrate, gop: c.gop };
        let e = d.0.create_video_encoder(desc).check()?;
        unsafe { out(encoder, CompushadyVideoEncoder(e)) }
    })
}

/// Encodes `picture` (an NV12 texture of the encoder's size): one access unit, Annex B, into
/// `*data`/`*size` (free with `compushady_bytes_free`). An IDR frame when `force_idr` is nonzero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_encoder_encode(encoder: *const CompushadyVideoEncoder, picture: *const CompushadyResource, force_idr: u32, data: *mut *mut u8, size: *mut usize) -> i32 {
    guard(|| {
        let (e, p) = unsafe { (obj(encoder)?, obj(picture)?) };
        if force_idr != 0 {
            e.0.request_idr();
        }
        let bytes = e.0.encode(&p.0).check()?;
        unsafe { owned_bytes(bytes, data, size) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_encoder_destroy(encoder: *mut CompushadyVideoEncoder) {
    unsafe { free(encoder) }
}

// ---------------------------------------------------------------------------------------------
// Video decoding

pub struct CompushadyVideoDecoder(cs::VideoDecoder);

/// What a stream's headers say (`cs::VideoInfo`).
#[repr(C)]
pub struct CompushadyVideoInfo {
    pub width: u32,
    pub height: u32,
    pub max_references: u32,
    pub max_reorder: u32,
    pub full_range: u32,
    /// Bits of a sample: 8 or 10.
    pub bits: u32,
}

#[repr(C)]
pub struct CompushadyVideoDecoderDesc {
    /// 0 = H.264, 1 = H.265, 2 = AV1.
    pub codec: u32,
    pub width: u32,
    pub height: u32,
    /// 1 to 16.
    pub max_references: u32,
    /// Bits of a sample: 8 (or 0), for NV12 pictures, or 10 (H.265 and AV1), for P010 ones.
    pub bits: u32,
}

fn video_codec(codec: u32) -> Result<cs::VideoCodec, i32> {
    Ok(match codec {
        0 => cs::VideoCodec::H264,
        1 => cs::VideoCodec::H265,
        2 => cs::VideoCodec::Av1,
        _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("unknown video codec {codec}"))),
    })
}

/// The size, the references and the bits of a stream, from `data`, a part of it with its headers (its
/// first access unit, say): what to create its decoder with. `codec` as in
/// `CompushadyVideoDecoderDesc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_info(codec: u32, data: *const u8, size: usize, info: *mut CompushadyVideoInfo) -> i32 {
    guard(|| {
        let i = video_codec(codec)?.info(unsafe { bytes_arg(data, size) }).check()?;
        let info = unsafe { info.as_mut() }.ok_or_else(|| value_error("unexpected NULL output pointer".into()))?;
        *info = CompushadyVideoInfo { width: i.width, height: i.height, max_references: i.max_references, max_reorder: i.max_reorder, full_range: i.full_range as u32, bits: i.bits };
        Ok(())
    })
}

/// The access units of a whole stream (Annex B; AV1's low overhead format): their number goes to `*count`, and the offset
/// and size of the first `capacity` of them to `offsets` and `sizes` (NULL with `capacity` 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_access_units(codec: u32, data: *const u8, size: usize, offsets: *mut usize, sizes: *mut usize, capacity: usize, count: *mut usize) -> i32 {
    guard(|| {
        let stream = unsafe { bytes_arg(data, size) };
        let units = video_codec(codec)?.access_units(stream);
        if count.is_null() || (capacity > 0 && (offsets.is_null() || sizes.is_null())) {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        unsafe { *count = units.len() };
        for (i, unit) in units.iter().take(capacity).enumerate() {
            unsafe {
                *offsets.add(i) = unit.as_ptr() as usize - stream.as_ptr() as usize;
                *sizes.add(i) = unit.len();
            }
        }
        Ok(())
    })
}

/// A decoder of `desc->codec` into NV12 (P010 for 10 bits) textures of `desc->width` x `desc->height` (even). UNSUPPORTED
/// where the device has no decoder (Vulkan needs video enabled: COMPUSHADY_VIDEO=1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_video_decoder(device: *const CompushadyDevice, desc: *const CompushadyVideoDecoderDesc, decoder: *mut *mut CompushadyVideoDecoder) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let c = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL video decoder desc".into()))?;
        let desc = cs::VideoDecoderDesc { codec: video_codec(c.codec)?, width: c.width, height: c.height, max_references: c.max_references, bits: if c.bits == 0 { 8 } else { c.bits } };
        let v = d.0.create_video_decoder(desc).check()?;
        unsafe { out(decoder, CompushadyVideoDecoder(v)) }
    })
}

/// Decodes the stream's next access unit (Annex B; a temporal unit for AV1) into `picture`, a texture of the
/// decoder's size and format. `order` grows from a picture to the next one shown, `key` is nonzero where
/// decoding can start; both may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_decoder_decode(
    decoder: *const CompushadyVideoDecoder,
    data: *const u8,
    size: usize,
    picture: *const CompushadyResource,
    order: *mut i64,
    key: *mut u32,
) -> i32 {
    guard(|| {
        let (d, p) = unsafe { (obj(decoder)?, obj(picture)?) };
        let decoded = d.0.decode(unsafe { bytes_arg(data, size) }, &p.0).check()?;
        unsafe {
            if let Some(o) = order.as_mut() {
                *o = decoded.order;
            }
            if let Some(k) = key.as_mut() {
                *k = decoded.key as u32;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_video_decoder_destroy(decoder: *mut CompushadyVideoDecoder) {
    unsafe { free(decoder) }
}

// ---------------------------------------------------------------------------------------------
// Ray tracing: acceleration structures and ray tracing pipelines

pub struct CompushadyBlas(cs::Blas);
pub struct CompushadyTlas(cs::Tlas);
pub struct CompushadyRayTracer(cs::RayTracer);

/// A BLAS of triangles: 3 x f32 positions every `vertex_stride` bytes; `indices` (u32) may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_blas_triangles(
    device: *const CompushadyDevice,
    vertices: *const CompushadyResource,
    vertex_offset: u64,
    vertex_stride: u32,
    vertex_count: u32,
    indices: *const CompushadyResource,
    index_count: u32,
    blas: *mut *mut CompushadyBlas,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let v = unsafe { obj(vertices)? };
        let i = if indices.is_null() { None } else { Some(&unsafe { obj(indices)? }.0) };
        let b = d
            .0
            .create_blas(&[cs::BlasGeometry::Triangles { vertices: &v.0, vertex_offset, vertex_stride, vertex_count, indices: i, index_offset: 0, index_count }])
            .check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

/// A BLAS of procedural boxes: 6 x f32 (min xyz, max xyz) every `stride` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_blas_aabbs(device: *const CompushadyDevice, aabbs: *const CompushadyResource, offset: u64, stride: u32, count: u32, blas: *mut *mut CompushadyBlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let a = unsafe { obj(aabbs)? };
        let b = d.0.create_blas(&[cs::BlasGeometry::Aabbs { aabbs: &a.0, offset, stride, count }]).check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_blas_free(blas: *mut CompushadyBlas) {
    unsafe { free(blas) }
}

/// Bytes of GPU memory `blas` takes (the room reserved at creation; BLASes are not compacted).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_blas_size(blas: *const CompushadyBlas) -> u64 {
    unsafe { blas.as_ref() }.map_or(0, |b| b.0.size())
}

/// Writes `blas` as a NativeResource (40 bytes) for another copy of compushady sharing its
/// device (`compushady_device_adopt_blas`). Vulkan, D3D12 and Metal; UNSUPPORTED elsewhere.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_blas_export_native(blas: *const CompushadyBlas, native: *mut cs::NativeResource) -> i32 {
    guard(|| {
        let n = unsafe { obj(blas)? }.0.export_native().check()?;
        *unsafe { native.as_mut() }.ok_or_else(|| value_error("NULL native resource".into()))? = n;
        Ok(())
    })
}

/// Writes `tlas` as a NativeResource (40 bytes) for another copy of compushady sharing its
/// device (`compushady_device_adopt_tlas`). Vulkan, D3D12 and Metal; UNSUPPORTED elsewhere.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_export_native(tlas: *const CompushadyTlas, native: *mut cs::NativeResource) -> i32 {
    guard(|| {
        let n = unsafe { obj(tlas)? }.0.export_native().check()?;
        *unsafe { native.as_mut() }.ok_or_else(|| value_error("NULL native resource".into()))? = n;
        Ok(())
    })
}

/// A built BLAS exported by the other copy sharing `device`: for this copy's TLASes, never
/// built here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_blas(device: *const CompushadyDevice, native: *const cs::NativeResource, blas: *mut *mut CompushadyBlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("NULL native resource".into()))?;
        let b = unsafe { d.0.adopt_blas(n) }.check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

/// A TLAS of room for `max_instances` exported by the other copy sharing `device`: to trace,
/// never built here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_adopt_tlas(device: *const CompushadyDevice, native: *const cs::NativeResource, max_instances: u32, tlas: *mut *mut CompushadyTlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let n = unsafe { native.as_ref() }.ok_or_else(|| value_error("NULL native resource".into()))?;
        let t = unsafe { d.0.adopt_tlas(n, max_instances) }.check()?;
        unsafe { out(tlas, CompushadyTlas(t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_tlas(device: *const CompushadyDevice, max_instances: u32, tlas: *mut *mut CompushadyTlas) -> i32 {
    guard(|| {
        let t = unsafe { obj(device)? }.0.create_tlas(max_instances).check()?;
        unsafe { out(tlas, CompushadyTlas(t)) }
    })
}

pub const COMPUSHADY_GEOMETRY_TRIANGLES: u32 = 0;
pub const COMPUSHADY_GEOMETRY_AABBS: u32 = 1;
pub const COMPUSHADY_VERTEX_F32X3: u32 = 0;
pub const COMPUSHADY_VERTEX_F16X4: u32 = 1;
pub const COMPUSHADY_VERTEX_SNORM16X4: u32 = 2;
pub const COMPUSHADY_INDEX_U32: u32 = 0;
pub const COMPUSHADY_INDEX_U16: u32 = 1;
pub const COMPUSHADY_INDEX_NONE: u32 = 2;
/// `CompushadyGeometryDesc::flags` bits (0: opaque, duplicate any-hit allowed).
pub const COMPUSHADY_GEOMETRY_NON_OPAQUE: u32 = 1;
pub const COMPUSHADY_GEOMETRY_NO_DUPLICATE_ANY_HIT: u32 = 2;
pub const COMPUSHADY_PREFER_FAST_TRACE: u32 = 0;
pub const COMPUSHADY_PREFER_FAST_BUILD: u32 = 1;
pub const COMPUSHADY_BUILD: u32 = 0;
pub const COMPUSHADY_UPDATE: u32 = 1;
/// Instance flag bits (the D3D12, Vulkan and Metal values).
pub const COMPUSHADY_INSTANCE_NO_CULL: u32 = 1;
pub const COMPUSHADY_INSTANCE_FRONT_CCW: u32 = 2;
pub const COMPUSHADY_INSTANCE_FORCE_OPAQUE: u32 = 4;
pub const COMPUSHADY_INSTANCE_FORCE_NON_OPAQUE: u32 = 8;

/// The shape of one BLAS geometry. Triangles use `vertex_format`, `max_vertices`,
/// `index_format` and `max_indices`; boxes use `max_aabbs`.
#[repr(C)]
pub struct CompushadyGeometryDesc {
    pub kind: u32,
    pub vertex_format: u32,
    pub max_vertices: u32,
    pub index_format: u32,
    pub max_indices: u32,
    pub max_aabbs: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct CompushadyBlasDesc {
    pub geometry: *const CompushadyGeometryDesc,
    pub count: u32,
    pub prefer: u32,
    pub allow_update: u32,
}

#[repr(C)]
pub struct CompushadyTlasDesc {
    pub max_instances: u32,
    pub prefer: u32,
    pub allow_update: u32,
}

/// The buffers of one geometry of a BLAS build. Triangles: `buffer` holds `count` vertices
/// every `stride` bytes from `offset`; `indices` (NULL: none) holds `index_count` indices from
/// `index_offset`. Boxes: `buffer` holds `count` boxes every `stride` bytes from `offset`.
#[repr(C)]
pub struct CompushadyBlasGeometry {
    pub kind: u32,
    pub buffer: *const CompushadyResource,
    pub offset: u64,
    pub stride: u32,
    pub count: u32,
    pub indices: *const CompushadyResource,
    pub index_offset: u64,
    pub index_count: u32,
}

fn bad(what: &str) -> i32 {
    set_error(COMPUSHADY_ERROR_VALUE, what.into())
}

fn accel_flags(prefer: u32, allow_update: u32) -> Result<cs::AccelFlags, i32> {
    let prefer = match prefer {
        COMPUSHADY_PREFER_FAST_TRACE => cs::BuildPreference::FastTrace,
        COMPUSHADY_PREFER_FAST_BUILD => cs::BuildPreference::FastBuild,
        _ => return Err(bad("unknown build preference")),
    };
    if allow_update > 1 {
        return Err(bad("allow_update must be 0 or 1"));
    }
    Ok(cs::AccelFlags { prefer, allow_update: allow_update != 0, ..Default::default() })
}

fn build_mode(mode: u32) -> Result<cs::BuildMode, i32> {
    match mode {
        COMPUSHADY_BUILD => Ok(cs::BuildMode::Build),
        COMPUSHADY_UPDATE => Ok(cs::BuildMode::Update),
        _ => Err(bad("unknown build mode")),
    }
}

fn geometry_flags(flags: u32) -> Result<cs::GeometryFlags, i32> {
    if flags & !(COMPUSHADY_GEOMETRY_NON_OPAQUE | COMPUSHADY_GEOMETRY_NO_DUPLICATE_ANY_HIT) != 0 {
        return Err(bad("unknown geometry flag bits"));
    }
    Ok(cs::GeometryFlags { opaque: flags & COMPUSHADY_GEOMETRY_NON_OPAQUE == 0, no_duplicate_any_hit: flags & COMPUSHADY_GEOMETRY_NO_DUPLICATE_ANY_HIT != 0 })
}

fn instance_flags(bits: u32) -> Result<cs::InstanceFlags, i32> {
    let known = COMPUSHADY_INSTANCE_NO_CULL | COMPUSHADY_INSTANCE_FRONT_CCW | COMPUSHADY_INSTANCE_FORCE_OPAQUE | COMPUSHADY_INSTANCE_FORCE_NON_OPAQUE;
    if bits & !known != 0 {
        return Err(bad("unknown instance flag bits"));
    }
    Ok(cs::InstanceFlags {
        no_cull: bits & COMPUSHADY_INSTANCE_NO_CULL != 0,
        front_ccw: bits & COMPUSHADY_INSTANCE_FRONT_CCW != 0,
        force_opaque: bits & COMPUSHADY_INSTANCE_FORCE_OPAQUE != 0,
        force_non_opaque: bits & COMPUSHADY_INSTANCE_FORCE_NON_OPAQUE != 0,
    })
}

fn vertex_format(format: u32) -> Result<cs::VertexFormat, i32> {
    Ok(match format {
        COMPUSHADY_VERTEX_F32X3 => cs::VertexFormat::F32x3,
        COMPUSHADY_VERTEX_F16X4 => cs::VertexFormat::F16x4,
        COMPUSHADY_VERTEX_SNORM16X4 => cs::VertexFormat::Snorm16x4,
        _ => return Err(bad("unknown vertex format")),
    })
}

fn geometry_desc(d: &CompushadyGeometryDesc) -> Result<cs::GeometryDesc, i32> {
    Ok(match d.kind {
        COMPUSHADY_GEOMETRY_TRIANGLES => cs::GeometryDesc::Triangles {
            vertex_format: vertex_format(d.vertex_format)?,
            max_vertices: d.max_vertices,
            index_format: match d.index_format {
                COMPUSHADY_INDEX_U32 => Some(cs::IndexFormat::U32),
                COMPUSHADY_INDEX_U16 => Some(cs::IndexFormat::U16),
                COMPUSHADY_INDEX_NONE => None,
                _ => return Err(bad("unknown index format")),
            },
            max_indices: d.max_indices,
            flags: geometry_flags(d.flags)?,
        },
        COMPUSHADY_GEOMETRY_AABBS => cs::GeometryDesc::Aabbs { max_count: d.max_aabbs, flags: geometry_flags(d.flags)? },
        _ => return Err(bad("unknown geometry kind")),
    })
}

/// An unbuilt BLAS; `compushady_command_list_build_blas` builds it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_blas_with(device: *const CompushadyDevice, desc: *const CompushadyBlasDesc, blas: *mut *mut CompushadyBlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { obj(desc)? };
        if desc.count > 0 && desc.geometry.is_null() {
            return Err(bad("unexpected NULL geometry"));
        }
        let raw = if desc.count > 0 { unsafe { slice::from_raw_parts(desc.geometry, desc.count as usize) } } else { &[] };
        let geometry = raw.iter().map(geometry_desc).collect::<Result<Vec<_>, i32>>()?;
        let b = d.0.create_blas_with(&cs::BlasDesc { geometry: &geometry, flags: accel_flags(desc.prefer, desc.allow_update)? }).check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

/// An unbuilt TLAS.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_tlas_with(device: *const CompushadyDevice, desc: *const CompushadyTlasDesc, tlas: *mut *mut CompushadyTlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { obj(desc)? };
        let t = d.0.create_tlas_with(&cs::TlasDesc { max_instances: desc.max_instances, flags: accel_flags(desc.prefer, desc.allow_update)? }).check()?;
        unsafe { out(tlas, CompushadyTlas(t)) }
    })
}

/// Build (`mode` 0) or update (1) `blas` from `count` geometries, in the order of its
/// description.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_blas(list: *mut CompushadyCommandList, blas: *const CompushadyBlas, geometry: *const CompushadyBlasGeometry, count: usize, mode: u32) -> i32 {
    guard(|| {
        let b = unsafe { obj(blas)? };
        let mode = build_mode(mode)?;
        if count > 0 && geometry.is_null() {
            return Err(bad("unexpected NULL geometry"));
        }
        let raw = if count > 0 { unsafe { slice::from_raw_parts(geometry, count) } } else { &[] };
        let mut converted = Vec::with_capacity(raw.len());
        for g in raw {
            let buffer = unsafe { obj(g.buffer)? };
            converted.push(match g.kind {
                COMPUSHADY_GEOMETRY_TRIANGLES => cs::BlasGeometry::Triangles {
                    vertices: &buffer.0,
                    vertex_offset: g.offset,
                    vertex_stride: g.stride,
                    vertex_count: g.count,
                    indices: if g.indices.is_null() { None } else { Some(&unsafe { obj(g.indices)? }.0) },
                    index_offset: g.index_offset,
                    index_count: g.index_count,
                },
                COMPUSHADY_GEOMETRY_AABBS => cs::BlasGeometry::Aabbs { aabbs: &buffer.0, offset: g.offset, stride: g.stride, count: g.count },
                _ => return Err(bad("unknown geometry kind")),
            });
        }
        unsafe { with_list(list, |l| l.build_blas(&b.0, &converted, mode).check()) }
    })
}

pub struct CompushadyClusters(cs::Clusters);

/// `ClusterLimits`: what one cluster can hold.
#[repr(C)]
pub struct CompushadyClusterLimits {
    pub max_vertices: u32,
    pub max_triangles: u32,
    pub max_geometry: u32,
}

/// `ClustersDesc`. `vertex_format` is `COMPUSHADY_VERTEX_*`, `prefer` as in `CompushadyBlasDesc`.
#[repr(C)]
pub struct CompushadyClustersDesc {
    pub count: u32,
    pub max_vertices: u32,
    pub max_triangles: u32,
    pub max_geometry: u32,
    pub vertex_format: u32,
    pub prefer: u32,
}

/// `Cluster`. `flags` as in `CompushadyGeometryDesc`.
#[repr(C)]
pub struct CompushadyCluster {
    pub id: u32,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub triangle_count: u32,
    pub geometry: u32,
    pub flags: u32,
}

/// `ClusterInput`. `index_size`: the bytes of one index (1, 2 or 4).
#[repr(C)]
pub struct CompushadyClusterInput {
    pub vertices: *const CompushadyResource,
    pub vertex_offset: u64,
    pub indices: *const CompushadyResource,
    pub index_offset: u64,
    pub vertex_stride: u32,
    pub index_size: u32,
}

/// What a cluster can hold: `COMPUSHADY_ERROR_UNSUPPORTED` on a device without cluster
/// acceleration structures.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_cluster_limits(device: *const CompushadyDevice, limits: *mut CompushadyClusterLimits) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        if limits.is_null() {
            return Err(bad("unexpected NULL limits"));
        }
        let l = d.0.cluster_limits().ok_or_else(|| cs::Error::Unsupported("cluster acceleration structures on this device".into())).check()?;
        unsafe { limits.write(CompushadyClusterLimits { max_vertices: l.max_vertices, max_triangles: l.max_triangles, max_geometry: l.max_geometry }) };
        Ok(())
    })
}

/// A set of cluster slots, none built (`Device::create_clusters`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_clusters(device: *const CompushadyDevice, desc: *const CompushadyClustersDesc, clusters: *mut *mut CompushadyClusters) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { obj(desc)? };
        let desc = cs::ClustersDesc {
            count: desc.count,
            max_vertices: desc.max_vertices,
            max_triangles: desc.max_triangles,
            max_geometry: desc.max_geometry,
            vertex_format: vertex_format(desc.vertex_format)?,
            prefer: accel_flags(desc.prefer, 0)?.prefer,
        };
        let c = d.0.create_clusters(&desc).check()?;
        unsafe { out(clusters, CompushadyClusters(c)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_clusters_free(clusters: *mut CompushadyClusters) {
    unsafe { free(clusters) }
}

/// The GPU address of a slot: `address(0) + slot * slot_size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_clusters_address(clusters: *const CompushadyClusters, slot: u32) -> u64 {
    unsafe { clusters.as_ref() }.map_or(0, |c| c.0.address(slot))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_clusters_slot_size(clusters: *const CompushadyClusters) -> u64 {
    unsafe { clusters.as_ref() }.map_or(0, |c| c.0.slot_size())
}

/// Bytes of GPU memory of the set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_clusters_size(clusters: *const CompushadyClusters) -> u64 {
    unsafe { clusters.as_ref() }.map_or(0, |c| c.0.size())
}

/// An unbuilt BLAS of at most `max_clusters` clusters of `clusters`
/// (`Device::create_cluster_blas`); `compushady_command_list_build_cluster_blas` builds it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_cluster_blas(device: *const CompushadyDevice, clusters: *const CompushadyClusters, max_clusters: u32, blas: *mut *mut CompushadyBlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let c = unsafe { obj(clusters)? };
        let b = d.0.create_cluster_blas(&c.0, max_clusters).check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

/// Build `count` clusters into slots `first..` of `clusters` (`CommandList::build_clusters`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_clusters(
    list: *mut CompushadyCommandList,
    clusters: *const CompushadyClusters,
    first: u32,
    input: *const CompushadyClusterInput,
    items: *const CompushadyCluster,
    count: usize,
) -> i32 {
    guard(|| {
        let c = unsafe { obj(clusters)? };
        let input = unsafe { obj(input)? };
        if count > 0 && items.is_null() {
            return Err(bad("unexpected NULL clusters"));
        }
        let raw = if count > 0 { unsafe { slice::from_raw_parts(items, count) } } else { &[] };
        let items = raw
            .iter()
            .map(|c| {
                Ok(cs::Cluster {
                    id: c.id,
                    first_vertex: c.first_vertex,
                    vertex_count: c.vertex_count,
                    first_index: c.first_index,
                    triangle_count: c.triangle_count,
                    geometry: c.geometry,
                    flags: geometry_flags(c.flags)?,
                })
            })
            .collect::<Result<Vec<_>, i32>>()?;
        let input = cs::ClusterInput {
            vertices: &unsafe { obj(input.vertices)? }.0,
            vertex_offset: input.vertex_offset,
            vertex_stride: input.vertex_stride,
            indices: &unsafe { obj(input.indices)? }.0,
            index_offset: input.index_offset,
            index_format: match input.index_size {
                1 => cs::ClusterIndexFormat::U8,
                2 => cs::ClusterIndexFormat::U16,
                4 => cs::ClusterIndexFormat::U32,
                _ => return Err(bad("the index size of clusters is 1, 2 or 4")),
            },
        };
        unsafe { with_list(list, |l| l.build_clusters(&c.0, first, &input, &items).check()) }
    })
}

/// Build a BLAS of clusters from `count` slots of its set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_cluster_blas(list: *mut CompushadyCommandList, blas: *const CompushadyBlas, slots: *const u32, count: usize) -> i32 {
    guard(|| {
        let b = unsafe { obj(blas)? };
        if count > 0 && slots.is_null() {
            return Err(bad("unexpected NULL slots"));
        }
        let slots = if count > 0 { unsafe { slice::from_raw_parts(slots, count) } } else { &[] };
        unsafe { with_list(list, |l| l.build_cluster_blas(&b.0, cs::ClusterRefs::Slots(slots)).check()) }
    })
}

/// Build a BLAS of clusters from the `count` 64-bit cluster addresses at `offset` of `buffer`,
/// read when the GPU runs the build (`ClusterRefs::Addresses`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_cluster_blas_from(list: *mut CompushadyCommandList, blas: *const CompushadyBlas, buffer: *const CompushadyResource, offset: u64, count: u32) -> i32 {
    guard(|| {
        let b = unsafe { obj(blas)? };
        let buffer = &unsafe { obj(buffer)? }.0;
        unsafe { with_list(list, |l| l.build_cluster_blas(&b.0, cs::ClusterRefs::Addresses { buffer, offset, count }).check()) }
    })
}

pub struct CompushadyMicromap(cs::Micromap);

/// One part of a micromap's usage: `count` triangles subdivided `subdivision_level` times, in
/// `format` (1 two-state, 2 four-state).
#[repr(C)]
pub struct CompushadyMicromapUsage {
    pub count: u32,
    pub subdivision_level: u32,
    pub format: u32,
}

/// The micromap of one BLAS geometry (`micromap` NULL: none): triangle `t` uses micromap
/// triangle `indices[t] + base_triangle` or a special index (`MICROMAP_FULLY_*`).
#[repr(C)]
pub struct CompushadyBlasMicromap {
    pub micromap: *const CompushadyMicromap,
    pub indices: *const CompushadyResource,
    pub index_offset: u64,
    pub index_format: u32,
    pub base_triangle: u32,
}

/// Whether the device has the feature named `name`, a yes-or-no field of `Capabilities`
/// ("raytracing", "mesh_shader"): `*has` is 1 or 0. `COMPUSHADY_ERROR_VALUE` for an unknown name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_feature(device: *const CompushadyDevice, name: *const c_char, has: *mut u32) -> i32 {
    guard(|| {
        let caps = unsafe { obj(device)? }.0.capabilities();
        let name = unsafe { str_arg(name)? };
        let has = unsafe { has.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL has".into()))?;
        let value = caps.feature(name).ok_or_else(|| {
            let known: Vec<_> = caps.features().map(|(n, _)| n).collect();
            set_error(COMPUSHADY_ERROR_VALUE, format!("unknown feature '{name}', expected one of {}", known.join(", ")))
        })?;
        *has = value as u32;
        Ok(())
    })
}

/// 1 when the device has opacity micromaps (`Capabilities::opacity_micromap`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_opacity_micromap(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().opacity_micromap) as u32
}

/// An unbuilt opacity micromap with room for `count` usage parts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_micromap(device: *const CompushadyDevice, usage: *const CompushadyMicromapUsage, count: usize, micromap: *mut *mut CompushadyMicromap) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        if count > 0 && usage.is_null() {
            return Err(bad("unexpected NULL usage"));
        }
        let raw = if count > 0 { unsafe { slice::from_raw_parts(usage, count) } } else { &[] };
        let usage = raw
            .iter()
            .map(|u| {
                Ok(cs::MicromapUsage {
                    count: u.count,
                    subdivision_level: u.subdivision_level,
                    format: match u.format {
                        1 => cs::MicromapFormat::TwoState,
                        2 => cs::MicromapFormat::FourState,
                        _ => return Err(bad("unknown micromap format")),
                    },
                })
            })
            .collect::<Result<Vec<_>, i32>>()?;
        let m = d.0.create_micromap(&usage).check()?;
        unsafe { out(micromap, CompushadyMicromap(m)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_micromap_free(micromap: *mut CompushadyMicromap) {
    unsafe { free(micromap) }
}

/// Bytes of GPU memory the built micromap takes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_micromap_size(micromap: *const CompushadyMicromap) -> u64 {
    unsafe { micromap.as_ref() }.map_or(0, |m| m.0.size())
}

/// Build `micromap` from the packed opacity bits in `data` and its 8-byte triangle records in
/// `triangles` (both at 256-byte aligned offsets).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_micromap(list: *mut CompushadyCommandList, micromap: *const CompushadyMicromap, data: *const CompushadyResource, data_offset: u64, triangles: *const CompushadyResource, triangles_offset: u64) -> i32 {
    guard(|| {
        let m = unsafe { obj(micromap)? };
        let data = unsafe { obj(data)? };
        let triangles = unsafe { obj(triangles)? };
        unsafe { with_list(list, |l| l.build_micromap(&m.0, &data.0, data_offset, &triangles.0, triangles_offset).check()) }
    })
}

/// As `compushady_device_create_blas_with`, with one micromap per geometry (`micromaps`: as
/// many entries as `desc->count`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_blas_with_micromaps(device: *const CompushadyDevice, desc: *const CompushadyBlasDesc, micromaps: *const CompushadyBlasMicromap, blas: *mut *mut CompushadyBlas) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let desc = unsafe { obj(desc)? };
        if desc.count > 0 && (desc.geometry.is_null() || micromaps.is_null()) {
            return Err(bad("unexpected NULL geometry or micromaps"));
        }
        let raw = if desc.count > 0 { unsafe { slice::from_raw_parts(desc.geometry, desc.count as usize) } } else { &[] };
        let geometry = raw.iter().map(geometry_desc).collect::<Result<Vec<_>, i32>>()?;
        let raw_maps = if desc.count > 0 { unsafe { slice::from_raw_parts(micromaps, desc.count as usize) } } else { &[] };
        let mut maps = Vec::with_capacity(raw_maps.len());
        for m in raw_maps {
            if m.micromap.is_null() {
                maps.push(None);
                continue;
            }
            maps.push(Some(cs::BlasMicromap {
                micromap: &unsafe { obj(m.micromap)? }.0,
                indices: &unsafe { obj(m.indices)? }.0,
                index_offset: m.index_offset,
                index_format: match m.index_format {
                    COMPUSHADY_INDEX_U32 => cs::IndexFormat::U32,
                    COMPUSHADY_INDEX_U16 => cs::IndexFormat::U16,
                    _ => return Err(bad("unknown micromap index format")),
                },
                base_triangle: m.base_triangle,
            }));
        }
        let b = d.0.create_blas_with_micromaps(&cs::BlasDesc { geometry: &geometry, flags: accel_flags(desc.prefer, desc.allow_update)? }, &maps).check()?;
        unsafe { out(blas, CompushadyBlas(b)) }
    })
}

/// The instances of a TLAS build from the C arrays (`masks`, `hit_groups` and `flags` may be NULL).
unsafe fn tlas_instances<'a>(blases: &[&'a CompushadyBlas], transforms: *const f32, ids: *const u32, masks: *const u8, hit_groups: *const u32, flags: *const u32) -> Result<Vec<cs::TlasInstance<'a>>, i32> {
    let n = blases.len();
    if n > 0 && (transforms.is_null() || ids.is_null()) {
        return Err(bad("unexpected NULL transforms or ids"));
    }
    let floats = n.checked_mul(12).ok_or_else(|| bad("too many instances"))?;
    let transforms = if n > 0 { unsafe { slice::from_raw_parts(transforms, floats) } } else { &[] };
    let ids = if n > 0 { unsafe { slice::from_raw_parts(ids, n) } } else { &[] };
    let masks = if masks.is_null() { None } else { Some(unsafe { slice::from_raw_parts(masks, n) }) };
    let hit_groups = if hit_groups.is_null() { None } else { Some(unsafe { slice::from_raw_parts(hit_groups, n) }) };
    let flags = if flags.is_null() { None } else { Some(unsafe { slice::from_raw_parts(flags, n) }) };
    (0..n)
        .map(|i| {
            let m = &transforms[i * 12..i * 12 + 12];
            let mut instance = cs::TlasInstance::new(&blases[i].0, [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]]], ids[i]);
            if let Some(masks) = masks {
                instance.mask = masks[i];
            }
            if let Some(hit_groups) = hit_groups {
                instance.hit_group = hit_groups[i];
            }
            if let Some(flags) = flags {
                instance.flags = instance_flags(flags[i])?;
            }
            Ok(instance)
        })
        .collect()
}

/// Rebuild a TLAS from `count` instances: `transforms` holds 12 floats (row-major 3x4) per
/// instance; `masks` and `hit_groups` may be NULL (0xff and 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_build(
    tlas: *const CompushadyTlas,
    blases: *const *const CompushadyBlas,
    transforms: *const f32,
    ids: *const u32,
    masks: *const u8,
    hit_groups: *const u32,
    count: u32,
) -> i32 {
    guard(|| {
        let t = unsafe { obj(tlas)? };
        let blases = unsafe { handles(blases, count)? };
        let instances = unsafe { tlas_instances(&blases, transforms, ids, masks, hit_groups, std::ptr::null())? };
        t.0.build(&instances).check()
    })
}

/// The TLAS as a resource (to bind as an SRV); free it with `compushady_resource_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_resource(tlas: *const CompushadyTlas, resource: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let t = unsafe { obj(tlas)? };
        unsafe { out(resource, CompushadyResource(t.0.resource().clone())) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_free(tlas: *mut CompushadyTlas) {
    unsafe { free(tlas) }
}

/// TLAS instances that `compushady_command_list_build_tlas_from` builds from as they stand when
/// the list is submitted: a recorded list sees every `compushady_tlas_instances_write`.
pub struct CompushadyTlasInstances(cs::TlasInstances);

/// Room for `max_instances` TLAS instances, none written yet; `COMPUSHADY_ERROR_UNSUPPORTED`
/// without ray tracing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_tlas_instances(device: *const CompushadyDevice, max_instances: u32, instances: *mut *mut CompushadyTlasInstances) -> i32 {
    guard(|| {
        let i = unsafe { obj(device)? }.0.create_tlas_instances(max_instances).check()?;
        unsafe { out(instances, CompushadyTlasInstances(i)) }
    })
}

/// The room the instances were created with (0 for NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_instances_max(instances: *const CompushadyTlasInstances) -> u32 {
    unsafe { instances.as_ref() }.map_or(0, |i| i.0.max_instances())
}

/// Replace the instances with `count` new ones, as `compushady_command_list_build_tlas` takes
/// them: `transforms` holds 12 floats (row-major 3x4) per instance; `masks`, `hit_groups` and
/// `flags` (COMPUSHADY_INSTANCE_*) may be NULL (0xff, 0 and 0). `COMPUSHADY_ERROR_VALUE` with
/// more than the maximum, or while a submission that reads them (a build) or writes them
/// (`compushady_command_list_write_tlas_transforms`) has not completed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_instances_write(
    instances: *const CompushadyTlasInstances,
    blases: *const *const CompushadyBlas,
    transforms: *const f32,
    ids: *const u32,
    masks: *const u8,
    hit_groups: *const u32,
    flags: *const u32,
    count: usize,
) -> i32 {
    guard(|| {
        let i = unsafe { obj(instances)? };
        let blases = unsafe { handles(blases, u32::try_from(count).map_err(|_| bad("too many instances"))?)? };
        let list = unsafe { tlas_instances(&blases, transforms, ids, masks, hit_groups, flags)? };
        i.0.write(&list).check()
    })
}

/// As `compushady_tlas_instances_write`, into instances `first..first + count`, keeping the
/// others. `COMPUSHADY_ERROR_VALUE` also when `first` is past the count written so far (no
/// holes) or the range is past the maximum. `count` 0 changes nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_instances_write_range(
    instances: *const CompushadyTlasInstances,
    first: u32,
    blases: *const *const CompushadyBlas,
    transforms: *const f32,
    ids: *const u32,
    masks: *const u8,
    hit_groups: *const u32,
    flags: *const u32,
    count: usize,
) -> i32 {
    guard(|| {
        let i = unsafe { obj(instances)? };
        let blases = unsafe { handles(blases, u32::try_from(count).map_err(|_| bad("too many instances"))?)? };
        let list = unsafe { tlas_instances(&blases, transforms, ids, masks, hit_groups, flags)? };
        i.0.write_range(first, &list).check()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_tlas_instances_free(instances: *mut CompushadyTlasInstances) {
    unsafe { free(instances) }
}

unsafe fn names<'a>(p: *const *const c_char, n: u32) -> Result<Vec<Option<&'a str>>, i32> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if p.is_null() {
        return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL name array".into()));
    }
    unsafe { slice::from_raw_parts(p, n as usize) }.iter().map(|s| if s.is_null() { Ok(None) } else { unsafe { str_arg(*s) }.map(Some) }).collect()
}

/// Create a ray tracing pipeline from a shader library. `hit_closest`, `hit_any` and
/// `hit_intersection` hold `hit_count` entry point names each (NULL entries: unused).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_raytracer(
    device: *const CompushadyDevice,
    code: *const u8,
    code_len: usize,
    binary_type: u32,
    raygen: *const c_char,
    miss: *const *const c_char,
    miss_count: u32,
    hit_closest: *const *const c_char,
    hit_any: *const *const c_char,
    hit_intersection: *const *const c_char,
    hit_count: u32,
    callable: *const *const c_char,
    callable_count: u32,
    max_payload_size: u32,
    max_attribute_size: u32,
    max_recursion: u32,
    cbv: *const *const CompushadyResource,
    cbv_count: u32,
    srv: *const *const CompushadyResource,
    srv_count: u32,
    uav: *const *const CompushadyResource,
    uav_count: u32,
    samplers: *const *const CompushadySampler,
    samplers_count: u32,
    push_size: u32,
    descriptor_heap: *const CompushadyDescriptorHeap,
    raytracer: *mut *mut CompushadyRayTracer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let binary_type = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
        let blob = cs::ShaderBlob { binary_type, code: unsafe { bytes_arg(code, code_len) }.to_vec(), entry_point: None, workgroup_size: [0; 3] };
        let raygen = unsafe { str_arg(raygen)? };
        let miss: Vec<&str> = unsafe { names(miss, miss_count)? }.into_iter().map(|m| m.unwrap_or_default()).collect();
        let callable: Vec<&str> = unsafe { names(callable, callable_count)? }.into_iter().map(|c| c.unwrap_or_default()).collect();
        let closest = unsafe { names(hit_closest, hit_count)? };
        let any = unsafe { names(hit_any, hit_count)? };
        let intersection = unsafe { names(hit_intersection, hit_count)? };
        let hit_groups: Vec<cs::HitGroup<'_>> = (0..hit_count as usize)
            .map(|i| cs::HitGroup { closest_hit: closest[i], any_hit: any[i], intersection: intersection[i] })
            .collect();
        let cbv: Vec<&cs::Resource> = unsafe { handles(cbv, cbv_count)? }.into_iter().map(|r| &r.0).collect();
        let srv: Vec<&cs::Resource> = unsafe { handles(srv, srv_count)? }.into_iter().map(|r| &r.0).collect();
        let uav: Vec<&cs::Resource> = unsafe { handles(uav, uav_count)? }.into_iter().map(|r| &r.0).collect();
        let samplers: Vec<&cs::Sampler> = unsafe { handles(samplers, samplers_count)? }.into_iter().map(|s| &s.0).collect();
        let r = d
            .0
            .create_raytracer(
                &blob,
                cs::RayTracerDesc {
                    heap: unsafe { descriptor_heap_arg(descriptor_heap)? },
                    raygen,
                    miss: &miss,
                    hit_groups: &hit_groups,
                    callable: &callable,
                    callable_libraries: &[],
                    max_payload_size,
                    max_attribute_size,
                    max_recursion,
                    cbv: &cbv,
                    srv: &srv,
                    uav: &uav,
                    samplers: &samplers,
                    named: &[],
                    named_samplers: &[],
                    bindless: 0,
                    push_size,
                    dynamic_cbv: &[],
                },
            )
            .check()?;
        unsafe { out(raytracer, CompushadyRayTracer(r)) }
    })
}

/// What `compushady_device_create_raytracer2` takes after the shader library: the arguments of
/// `compushady_device_create_raytracer` after `binary_type`, plus dynamic constant buffers. Set
/// `struct_size` to `sizeof(CompushadyRayTracerDesc)`.
#[repr(C)]
pub struct CompushadyRayTracerDesc {
    pub struct_size: usize,
    pub raygen: *const c_char,
    pub miss: *const *const c_char,
    pub miss_count: u32,
    pub hit_closest: *const *const c_char,
    pub hit_any: *const *const c_char,
    pub hit_intersection: *const *const c_char,
    pub hit_count: u32,
    pub callable: *const *const c_char,
    pub callable_count: u32,
    pub max_payload_size: u32,
    pub max_attribute_size: u32,
    pub max_recursion: u32,
    pub cbv: *const *const CompushadyResource,
    pub cbv_count: u32,
    pub srv: *const *const CompushadyResource,
    pub srv_count: u32,
    pub uav: *const *const CompushadyResource,
    pub uav_count: u32,
    pub samplers: *const *const CompushadySampler,
    pub samplers_count: u32,
    pub push_size: u32,
    pub heap: *const CompushadyDescriptorHeap,
    /// As in `CompushadyComputeDesc`.
    pub dynamic_cbv: *const u32,
    pub dynamic_cbv_count: u32,
}

/// `compushady_device_create_raytracer` with its arguments in a size-prefixed `desc` (not NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_raytracer2(
    device: *const CompushadyDevice,
    code: *const u8,
    code_len: usize,
    binary_type: u32,
    desc: *const CompushadyRayTracerDesc,
    raytracer: *mut *mut CompushadyRayTracer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let x = unsafe { sized(desc, "CompushadyRayTracerDesc")? }.ok_or_else(|| value_error("unexpected NULL CompushadyRayTracerDesc".into()))?;
        let blob = unsafe { blob_arg(code, code_len, binary_type, ptr::null())? };
        let raygen = unsafe { str_arg(x.raygen)? };
        let miss: Vec<&str> = unsafe { names(x.miss, x.miss_count)? }.into_iter().map(|m| m.unwrap_or_default()).collect();
        let callable: Vec<&str> = unsafe { names(x.callable, x.callable_count)? }.into_iter().map(|c| c.unwrap_or_default()).collect();
        let closest = unsafe { names(x.hit_closest, x.hit_count)? };
        let any = unsafe { names(x.hit_any, x.hit_count)? };
        let intersection = unsafe { names(x.hit_intersection, x.hit_count)? };
        let hit_groups: Vec<cs::HitGroup<'_>> = (0..x.hit_count as usize)
            .map(|i| cs::HitGroup { closest_hit: closest[i], any_hit: any[i], intersection: intersection[i] })
            .collect();
        let cbv: Vec<&cs::Resource> = unsafe { handles(x.cbv, x.cbv_count)? }.into_iter().map(|r| &r.0).collect();
        let srv: Vec<&cs::Resource> = unsafe { handles(x.srv, x.srv_count)? }.into_iter().map(|r| &r.0).collect();
        let uav: Vec<&cs::Resource> = unsafe { handles(x.uav, x.uav_count)? }.into_iter().map(|r| &r.0).collect();
        let samplers: Vec<&cs::Sampler> = unsafe { handles(x.samplers, x.samplers_count)? }.into_iter().map(|s| &s.0).collect();
        let r = d
            .0
            .create_raytracer(
                &blob,
                cs::RayTracerDesc {
                    heap: unsafe { descriptor_heap_arg(x.heap)? },
                    raygen,
                    miss: &miss,
                    hit_groups: &hit_groups,
                    callable: &callable,
                    callable_libraries: &[],
                    max_payload_size: x.max_payload_size,
                    max_attribute_size: x.max_attribute_size,
                    max_recursion: x.max_recursion,
                    cbv: &cbv,
                    srv: &srv,
                    uav: &uav,
                    samplers: &samplers,
                    named: &[],
                    named_samplers: &[],
                    bindless: 0,
                    push_size: x.push_size,
                    dynamic_cbv: unsafe { dynamic_cbv_arg(x.dynamic_cbv, x.dynamic_cbv_count)? },
                },
            )
            .check()?;
        unsafe { out(raytracer, CompushadyRayTracer(r)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_free(raytracer: *mut CompushadyRayTracer) {
    unsafe { free(raytracer) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_dispatch_rays(raytracer: *const CompushadyRayTracer, x: u32, y: u32, z: u32, push: *const u8, push_len: usize) -> i32 {
    guard(|| unsafe { obj(raytracer)? }.0.dispatch_rays(x, y, z, unsafe { bytes_arg(push, push_len) }).check())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_dispatch_rays_submit(
    raytracer: *const CompushadyRayTracer,
    x: u32,
    y: u32,
    z: u32,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let f = unsafe { obj(raytracer)? }.0.dispatch_rays_submit(x, y, z, unsafe { bytes_arg(push, push_len) }).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Like `compushady_raytracer_dispatch_rays`, with width, height and depth (3 x u32,
/// `DISPATCH_RAYS_ARGS_SIZE` bytes) read from `args` at `offset` (a multiple of 4; a Default or
/// Upload buffer, not sparse) when the GPU runs it; waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_dispatch_rays_indirect(
    raytracer: *const CompushadyRayTracer,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let (r, a) = unsafe { (obj(raytracer)?, obj(args)?) };
        r.0.dispatch_rays_indirect(&a.0, offset, unsafe { bytes_arg(push, push_len) }).check()
    })
}

/// Queue `compushady_raytracer_dispatch_rays_indirect` without waiting; `fence` receives its completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_dispatch_rays_indirect_submit(
    raytracer: *const CompushadyRayTracer,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let (r, a) = unsafe { (obj(raytracer)?, obj(args)?) };
        let f = r.0.dispatch_rays_indirect_submit(&a.0, offset, unsafe { bytes_arg(push, push_len) }).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Rebind slot `index` of `class` (0 = CBV, 1 = SRV, 2 = UAV).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_raytracer_bind(raytracer: *const CompushadyRayTracer, class: u32, index: u32, resource: *const CompushadyResource) -> i32 {
    guard(|| {
        let (t, r) = unsafe { (obj(raytracer)?, obj(resource)?) };
        match class {
            0 => t.0.bind_cbv(index, &r.0),
            1 => t.0.bind_srv(index, &r.0),
            2 => t.0.bind_uav(index, &r.0),
            _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid binding class {class}"))),
        }
        .check()
    })
}

// ---------------------------------------------------------------------------------------------
// Rasterizer (graphics pipelines)

pub struct CompushadyRasterizer(cs::Rasterizer);

unsafe fn blob_arg(code: *const u8, code_len: usize, binary_type: u32, entry_point: *const c_char) -> Result<cs::ShaderBlob, i32> {
    let binary_type = cs::ShaderBinaryType::from_u32(binary_type).ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, format!("invalid shader binary type {binary_type}")))?;
    let entry_point = if entry_point.is_null() { None } else { Some(unsafe { str_arg(entry_point)? }.to_string()) };
    Ok(cs::ShaderBlob { binary_type, code: unsafe { bytes_arg(code, code_len) }.to_vec(), entry_point, workgroup_size: [0; 3] })
}

/// Create a graphics pipeline from a vertex and a pixel shader blob (entry points may be NULL:
/// taken from the blobs). `rtv` are 2D textures of the same size, `dsv` (may be NULL) a
/// D32_FLOAT texture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_rasterizer(
    device: *const CompushadyDevice,
    vs_code: *const u8,
    vs_len: usize,
    vs_binary_type: u32,
    vs_entry_point: *const c_char,
    ps_code: *const u8,
    ps_len: usize,
    ps_binary_type: u32,
    ps_entry_point: *const c_char,
    rtv: *const *const CompushadyResource,
    rtv_count: u32,
    dsv: *const CompushadyResource,
    cbv: *const *const CompushadyResource,
    cbv_count: u32,
    srv: *const *const CompushadyResource,
    srv_count: u32,
    uav: *const *const CompushadyResource,
    uav_count: u32,
    samplers: *const *const CompushadySampler,
    samplers_count: u32,
    push_size: u32,
    wireframe: u32,
    ccw: u32,
    bindless: u32,
    descriptor_heap: *const CompushadyDescriptorHeap,
    rasterizer: *mut *mut CompushadyRasterizer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let vs = unsafe { blob_arg(vs_code, vs_len, vs_binary_type, vs_entry_point)? };
        let ps = unsafe { blob_arg(ps_code, ps_len, ps_binary_type, ps_entry_point)? };
        let lists = unsafe { RasterizerLists::new(rtv, rtv_count, dsv, cbv, cbv_count, srv, srv_count, uav, uav_count, samplers, samplers_count, descriptor_heap)? };
        let r = d.0.create_rasterizer(&vs, &ps, lists.desc(push_size, wireframe, ccw, bindless)).check()?;
        unsafe { out(rasterizer, CompushadyRasterizer(r)) }
    })
}

/// Blend factors (`BlendFactor` in declaration order, from 0: Zero, One, Src, OneMinusSrc,
/// SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha, OneMinusDstAlpha, SrcAlphaSaturated,
/// Constant, OneMinusConstant, Src1, OneMinusSrc1, Src1Alpha, OneMinusSrc1Alpha) and operation
/// (0 Add, 1 Subtract, 2 ReverseSubtract, 3 Min, 4 Max) of one blend component.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadyBlendComponent {
    pub src: u32,
    pub dst: u32,
    pub op: u32,
}

/// Blending of one colour target; `write_mask`: R = 1, G = 2, B = 4, A = 8.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadyBlendState {
    pub color: CompushadyBlendComponent,
    pub alpha: CompushadyBlendComponent,
    pub write_mask: u32,
}

/// What `compushady_device_create_rasterizer` takes after the shaders, then the raster state.
/// A zeroed descriptor reproduces `compushady_device_create_rasterizer` with no targets.
#[repr(C)]
pub struct CompushadyRasterizerDesc {
    pub rtv: *const *const CompushadyResource,
    pub rtv_count: u32,
    pub dsv: *const CompushadyResource,
    pub cbv: *const *const CompushadyResource,
    pub cbv_count: u32,
    pub srv: *const *const CompushadyResource,
    pub srv_count: u32,
    pub uav: *const *const CompushadyResource,
    pub uav_count: u32,
    pub samplers: *const *const CompushadySampler,
    pub samplers_count: u32,
    pub push_size: u32,
    pub wireframe: u32,
    pub ccw: u32,
    pub bindless: u32,
    pub heap: *const CompushadyDescriptorHeap,
    /// Formats of the colour targets (none: those of `rtv`).
    pub rtv_formats: *const u32,
    pub rtv_formats_count: u32,
    /// Format of the depth target; 0: that of `dsv` (or no depth).
    pub dsv_format: u32,
    /// One per colour target, or none (no blending, all channels written).
    pub blend: *const CompushadyBlendState,
    pub blend_count: u32,
    /// 0 = Less (the default), 1 Never, 2 Less, 3 Equal, 4 LessEqual, 5 Greater, 6 NotEqual,
    /// 7 GreaterEqual, 8 Always.
    pub depth_compare: u32,
    /// Non-zero: do not write depth.
    pub depth_write_disable: u32,
    pub depth_bias_constant: i32,
    pub depth_bias_slope: f32,
    pub depth_bias_clamp: f32,
    /// 0 = Back (the default), 1 None, 2 Front, 3 Back.
    pub cull: u32,
    /// 0 TriangleList, 1 TriangleStrip, 2 LineList, 3 LineStrip, 4 PointList.
    pub topology: u32,
}

/// Targets and bindings of a graphics pipeline, as the create functions take them.
struct RasterizerLists<'a> {
    rtv: Vec<&'a cs::Resource>,
    dsv: Option<&'a cs::Resource>,
    cbv: Vec<&'a cs::Resource>,
    srv: Vec<&'a cs::Resource>,
    uav: Vec<&'a cs::Resource>,
    samplers: Vec<&'a cs::Sampler>,
    heap: Option<&'a cs::DescriptorHeap>,
}

impl<'a> RasterizerLists<'a> {
    #[allow(clippy::too_many_arguments)]
    unsafe fn new(
        rtv: *const *const CompushadyResource,
        rtv_count: u32,
        dsv: *const CompushadyResource,
        cbv: *const *const CompushadyResource,
        cbv_count: u32,
        srv: *const *const CompushadyResource,
        srv_count: u32,
        uav: *const *const CompushadyResource,
        uav_count: u32,
        samplers: *const *const CompushadySampler,
        samplers_count: u32,
        heap: *const CompushadyDescriptorHeap,
    ) -> Result<Self, i32> {
        let resources = |p, n| -> Result<Vec<&'a cs::Resource>, i32> { Ok(unsafe { handles::<CompushadyResource>(p, n)? }.into_iter().map(|r| &r.0).collect()) };
        Ok(Self {
            rtv: resources(rtv, rtv_count)?,
            dsv: if dsv.is_null() { None } else { Some(&unsafe { obj(dsv)? }.0) },
            cbv: resources(cbv, cbv_count)?,
            srv: resources(srv, srv_count)?,
            uav: resources(uav, uav_count)?,
            samplers: unsafe { handles(samplers, samplers_count)? }.into_iter().map(|s| &s.0).collect(),
            heap: unsafe { descriptor_heap_arg(heap)? },
        })
    }

    fn desc(&self, push_size: u32, wireframe: u32, ccw: u32, bindless: u32) -> cs::RasterizerDesc<'_> {
        cs::RasterizerDesc {
            heap: self.heap,
            rtv: &self.rtv,
            dsv: self.dsv,
            cbv: &self.cbv,
            srv: &self.srv,
            uav: &self.uav,
            samplers: &self.samplers,
            push_size,
            wireframe: wireframe != 0,
            ccw: ccw != 0,
            bindless,
            ..Default::default()
        }
    }
}

fn value_error(msg: String) -> i32 {
    set_error(COMPUSHADY_ERROR_VALUE, msg)
}

fn blend_factor(v: u32) -> Result<cs::BlendFactor, i32> {
    use cs::BlendFactor::*;
    const FACTORS: [cs::BlendFactor; 17] = [
        Zero, One, Src, OneMinusSrc, SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha, OneMinusDstAlpha, SrcAlphaSaturated, Constant, OneMinusConstant, Src1, OneMinusSrc1,
        Src1Alpha, OneMinusSrc1Alpha,
    ];
    FACTORS.get(v as usize).copied().ok_or_else(|| value_error(format!("invalid blend factor {v} (0..16)")))
}

fn blend_component(c: &CompushadyBlendComponent) -> Result<cs::BlendComponent, i32> {
    use cs::BlendOp::*;
    let op = [Add, Subtract, ReverseSubtract, Min, Max].get(c.op as usize).copied().ok_or_else(|| value_error(format!("invalid blend operation {} (0..4)", c.op)))?;
    Ok(cs::BlendComponent { src: blend_factor(c.src)?, dst: blend_factor(c.dst)?, op })
}

fn blend_state(b: &CompushadyBlendState) -> Result<cs::BlendState, i32> {
    let write_mask = u8::try_from(b.write_mask).map_err(|_| value_error(format!("invalid write mask {:#x}", b.write_mask)))?;
    Ok(cs::BlendState { color: blend_component(&b.color)?, alpha: blend_component(&b.alpha)?, write_mask: cs::ColorWrites(write_mask) })
}

fn compare_op(v: u32) -> Result<cs::CompareOp, i32> {
    use cs::CompareOp::*;
    [Less, Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always].get(v as usize).copied().ok_or_else(|| value_error(format!("invalid depth compare {v} (0..8)")))
}

fn cull_mode(v: u32) -> Result<cs::CullMode, i32> {
    use cs::CullMode::*;
    [Back, None, Front, Back].get(v as usize).copied().ok_or_else(|| value_error(format!("invalid cull mode {v} (0..3)")))
}

fn topology(v: u32) -> Result<cs::Topology, i32> {
    use cs::Topology::*;
    [TriangleList, TriangleStrip, LineList, LineStrip, PointList].get(v as usize).copied().ok_or_else(|| value_error(format!("invalid topology {v} (0..4)")))
}

fn index_format(v: u32) -> Result<cs::IndexFormat, i32> {
    match v {
        0 => Ok(cs::IndexFormat::U16),
        1 => Ok(cs::IndexFormat::U32),
        _ => Err(value_error(format!("invalid index format {v} (0 U16, 1 U32)"))),
    }
}

/// `count` items at `p` (NULL only when `count` is 0).
unsafe fn array_arg<'a, T>(p: *const T, count: u32, what: &str) -> Result<&'a [T], i32> {
    match (count, p.is_null()) {
        (0, _) => Ok(&[]),
        (_, true) => Err(value_error(format!("unexpected NULL {what}"))),
        _ => Ok(unsafe { slice::from_raw_parts(p, count as usize) }),
    }
}

/// What `CompushadyRasterizerDesc2` adds to its `CompushadyRasterizerDesc` (the default: nothing).
#[derive(Clone, Copy, Default)]
struct RasterExtra<'a> {
    dynamic_cbv: &'a [u32],
    samples: u32,
    views: u32,
    alpha_to_coverage: bool,
    depth_clamp: bool,
    depth_bounds: bool,
    density_map: bool,
    conservative: bool,
    vertex_buffers: &'a [CompushadyVertexBufferLayout],
}

/// Run `create` with the `cs::RasterizerDesc` of `x` (None: all zero) and `extra`.
unsafe fn with_raster_desc(x: Option<&CompushadyRasterizerDesc>, extra: RasterExtra<'_>, create: impl FnOnce(cs::RasterizerDesc<'_>) -> cs::Result<cs::Rasterizer>) -> Result<cs::Rasterizer, i32> {
    // SAFETY: every field is an integer, a float or a nullable pointer: all zeros is valid.
    let zeroed: CompushadyRasterizerDesc = unsafe { std::mem::zeroed() };
    let x = x.unwrap_or(&zeroed);
    let lists = unsafe { RasterizerLists::new(x.rtv, x.rtv_count, x.dsv, x.cbv, x.cbv_count, x.srv, x.srv_count, x.uav, x.uav_count, x.samplers, x.samplers_count, x.heap)? };
    let rtv_formats: Vec<cs::Format> = unsafe { array_arg(x.rtv_formats, x.rtv_formats_count, "rtv_formats")? }.iter().map(|f| cs::Format(*f)).collect();
    let blend = unsafe { array_arg(x.blend, x.blend_count, "blend")? }.iter().map(blend_state).collect::<Result<Vec<_>, _>>()?;
    let depth = cs::DepthState {
        compare: compare_op(x.depth_compare)?,
        write: x.depth_write_disable == 0,
        bias: cs::DepthBias { constant: x.depth_bias_constant, slope: x.depth_bias_slope, clamp: x.depth_bias_clamp },
    };
    let mut attributes = Vec::new();
    for l in extra.vertex_buffers {
        let list = unsafe { array_arg(l.attributes, l.attributes_count, "vertex attributes")? };
        attributes.push(list.iter().map(|a| Ok(cs::VertexAttribute { location: a.location, format: attribute_format(a.format)?, offset: a.offset })).collect::<Result<Vec<_>, i32>>()?);
    }
    let vertex_buffers: Vec<_> =
        extra.vertex_buffers.iter().zip(&attributes).map(|(l, attributes)| cs::VertexBufferLayout { stride: l.stride, per_instance: l.per_instance != 0, attributes }).collect();
    let desc = cs::RasterizerDesc {
        vertex_buffers: &vertex_buffers,
        rtv_formats: &rtv_formats,
        dsv_format: if x.dsv_format == 0 { None } else { Some(cs::Format(x.dsv_format)) },
        blend: &blend,
        depth,
        cull: cull_mode(x.cull)?,
        topology: topology(x.topology)?,
        dynamic_cbv: extra.dynamic_cbv,
        samples: extra.samples,
        views: extra.views,
        alpha_to_coverage: extra.alpha_to_coverage,
        depth_clamp: extra.depth_clamp,
        depth_bounds: extra.depth_bounds,
        density_map: extra.density_map,
        conservative: extra.conservative,
        ..lists.desc(x.push_size, x.wireframe, x.ccw, x.bindless)
    };
    create(desc).check()
}

/// Create a graphics pipeline with raster state (`desc` may be NULL: all zero). Shaders as in
/// `compushady_device_create_rasterizer`. A pipeline with `rtv_formats`/`dsv_format` and no
/// targets draws only inside command list render passes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_rasterizer2(
    device: *const CompushadyDevice,
    vs_code: *const u8,
    vs_len: usize,
    vs_binary_type: u32,
    vs_entry_point: *const c_char,
    ps_code: *const u8,
    ps_len: usize,
    ps_binary_type: u32,
    ps_entry_point: *const c_char,
    desc: *const CompushadyRasterizerDesc,
    rasterizer: *mut *mut CompushadyRasterizer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let vs = unsafe { blob_arg(vs_code, vs_len, vs_binary_type, vs_entry_point)? };
        let ps = unsafe { blob_arg(ps_code, ps_len, ps_binary_type, ps_entry_point)? };
        let r = unsafe { with_raster_desc(desc.as_ref(), RasterExtra::default(), |desc| d.0.create_rasterizer(&vs, &ps, desc))? };
        unsafe { out(rasterizer, CompushadyRasterizer(r)) }
    })
}

/// `CompushadyRasterizerDesc` with a size prefix and the fields added since. Set `struct_size`
/// to `sizeof(CompushadyRasterizerDesc2)`.
#[repr(C)]
pub struct CompushadyRasterizerDesc2 {
    pub struct_size: usize,
    pub desc: CompushadyRasterizerDesc,
    /// As in `CompushadyComputeDesc`.
    pub dynamic_cbv: *const u32,
    pub dynamic_cbv_count: u32,
    /// Samples per pixel of the targets the pipeline draws into; 0: those of `rtv`/`dsv`, or 1
    /// for a pipeline of formats. Added after the first version of the struct: a `struct_size`
    /// that stops before it is read as 0.
    pub samples: u32,
    /// The views each draw renders to (multiview, `compushady_device_max_views`); 0 and 1: one.
    /// Added after `samples`: a `struct_size` that stops before it is read as 0.
    pub views: u32,
    /// The padding that followed `views` in the struct as it was then: never read.
    pub reserved: u32,
    /// Non-zero: the alpha the pixel shader writes to target 0 becomes a coverage mask over
    /// the samples of a multisampled target. This field and the ones below were added after
    /// `views`: a `struct_size` that stops before one of them reads it as 0.
    pub alpha_to_coverage: u32,
    /// Non-zero: fragments beyond the near and far planes are drawn at depth 0 or 1 instead of
    /// clipped (`compushady_device_has_depth_clamp`).
    pub depth_clamp: u32,
    /// Non-zero: the depth bounds test, its range set by
    /// `compushady_command_list_set_depth_bounds` (`compushady_device_has_depth_bounds`; needs
    /// a depth target).
    pub depth_bounds: u32,
    /// Non-zero: the pipeline draws in render passes with a density map
    /// (`compushady_command_list_set_density_map`), and only in those
    /// (`compushady_device_has_density_map`).
    pub density_map: u32,
    /// Non-zero: conservative rasterization, every pixel a triangle touches is drawn
    /// (`compushady_device_has_conservative_rasterization`; filled triangles only).
    pub conservative: u32,
    /// The padding after `conservative`: never read.
    pub reserved2: u32,
    /// The vertex buffers the vertex shader's inputs read, by slot (none: it reads its vertices
    /// itself), bound by `compushady_command_list_set_vertex_buffer`: the pipeline then draws in
    /// render passes only (`compushady_device_has_vertex_buffers`).
    pub vertex_buffers: *const CompushadyVertexBufferLayout,
    pub vertex_buffers_count: u32,
    /// The padding after `vertex_buffers_count`: never read.
    pub reserved3: u32,
}

/// One input of a vertex shader: its location, read `offset` bytes into each vertex.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompushadyVertexAttribute {
    pub location: u32,
    /// 0..3 float32 x1 to x4, 4 and 5 float16 x2 and x4, 6 and 7 snorm16 x2 and x4, 8 and 9
    /// unorm16 x2 and x4, 10 snorm8x4, 11 unorm8x4, 12 uint8x4, 13..16 uint32 x1 to x4, 17..20
    /// sint32 x1 to x4.
    pub format: u32,
    pub offset: u32,
}

/// A vertex buffer slot: bytes from one vertex (or, `per_instance`, instance) to the next, and
/// the attributes read from it.
#[repr(C)]
pub struct CompushadyVertexBufferLayout {
    pub attributes: *const CompushadyVertexAttribute,
    pub attributes_count: u32,
    pub stride: u32,
    pub per_instance: u32,
    pub reserved: u32,
}

fn attribute_format(v: u32) -> Result<cs::AttributeFormat, i32> {
    use cs::AttributeFormat::*;
    const FORMATS: [cs::AttributeFormat; 21] = [
        Float32, Float32x2, Float32x3, Float32x4, Float16x2, Float16x4, Snorm16x2, Snorm16x4, Unorm16x2, Unorm16x4, Snorm8x4, Unorm8x4, Uint8x4, Uint32, Uint32x2, Uint32x3, Uint32x4, Sint32, Sint32x2,
        Sint32x3, Sint32x4,
    ];
    FORMATS.get(v as usize).copied().ok_or_else(|| value_error(format!("invalid vertex attribute format {v} (0..20)")))
}

/// The `CompushadyRasterizerDesc` of `desc` (NULL: all zero), with what the struct adds to it.
unsafe fn raster_desc2<'a>(desc: *const CompushadyRasterizerDesc2) -> Result<(Option<&'a CompushadyRasterizerDesc>, RasterExtra<'a>), i32> {
    if desc.is_null() {
        return Ok((None, RasterExtra::default()));
    }
    // The struct as it was before `samples`: the same call, with no sample count.
    let first = std::mem::offset_of!(CompushadyRasterizerDesc2, samples);
    let size = unsafe { *(desc as *const usize) };
    if size < first {
        return Err(value_error(format!("CompushadyRasterizerDesc2.struct_size is {size}, less than the {first} bytes of its first version")));
    }
    let samples = if size >= first + std::mem::size_of::<u32>() { unsafe { (&raw const (*desc).samples).read_unaligned() } } else { 0 };
    let views_at = std::mem::offset_of!(CompushadyRasterizerDesc2, views);
    let views = if size >= views_at + std::mem::size_of::<u32>() { unsafe { (&raw const (*desc).views).read_unaligned() } } else { 0 };
    // A u32 field at `at`, 0 when the caller's struct stops before its end.
    let flag = |at: usize| size >= at + std::mem::size_of::<u32>() && unsafe { (desc as *const u8).add(at).cast::<u32>().read_unaligned() } != 0;
    let alpha_to_coverage = flag(std::mem::offset_of!(CompushadyRasterizerDesc2, alpha_to_coverage));
    let depth_clamp = flag(std::mem::offset_of!(CompushadyRasterizerDesc2, depth_clamp));
    let depth_bounds = flag(std::mem::offset_of!(CompushadyRasterizerDesc2, depth_bounds));
    let density_map = flag(std::mem::offset_of!(CompushadyRasterizerDesc2, density_map));
    let conservative = flag(std::mem::offset_of!(CompushadyRasterizerDesc2, conservative));
    let vertex_buffers = if size >= std::mem::offset_of!(CompushadyRasterizerDesc2, vertex_buffers_count) + std::mem::size_of::<u32>() {
        let (list, count) = unsafe { ((&raw const (*desc).vertex_buffers).read_unaligned(), (&raw const (*desc).vertex_buffers_count).read_unaligned()) };
        unsafe { array_arg(list, count, "vertex_buffers")? }
    } else {
        &[]
    };
    let (inner, dynamic_cbv, count) = unsafe { (&(*desc).desc, (*desc).dynamic_cbv, (*desc).dynamic_cbv_count) };
    let dynamic_cbv = unsafe { dynamic_cbv_arg(dynamic_cbv, count)? };
    Ok((Some(inner), RasterExtra { dynamic_cbv, samples, views, alpha_to_coverage, depth_clamp, depth_bounds, density_map, conservative, vertex_buffers }))
}

/// `compushady_device_create_rasterizer2` with a size-prefixed `desc` (NULL: all zero), which
/// also takes dynamic constant buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_rasterizer3(
    device: *const CompushadyDevice,
    vs_code: *const u8,
    vs_len: usize,
    vs_binary_type: u32,
    vs_entry_point: *const c_char,
    ps_code: *const u8,
    ps_len: usize,
    ps_binary_type: u32,
    ps_entry_point: *const c_char,
    desc: *const CompushadyRasterizerDesc2,
    rasterizer: *mut *mut CompushadyRasterizer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let vs = unsafe { blob_arg(vs_code, vs_len, vs_binary_type, vs_entry_point)? };
        let ps = unsafe { blob_arg(ps_code, ps_len, ps_binary_type, ps_entry_point)? };
        let (x, dynamic_cbv) = unsafe { raster_desc2(desc)? };
        let r = unsafe { with_raster_desc(x, dynamic_cbv, |desc| d.0.create_rasterizer(&vs, &ps, desc))? };
        unsafe { out(rasterizer, CompushadyRasterizer(r)) }
    })
}

/// 1 when the device has tessellation pipelines (`Capabilities::tessellation`): D3D12, and
/// Vulkan with `tessellationShader`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_tessellation(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().tessellation) as u32
}

/// A tessellation pipeline: a vertex shader that outputs control points, a hull (tessellation
/// control) shader, a domain (tessellation evaluation) shader and a pixel shader, blobs as in
/// `compushady_device_create_rasterizer3`. The vertices of every draw are patches of
/// `control_points` (1 to 32) each; `desc` (NULL: all zero) is that of
/// `compushady_device_create_rasterizer3`, its `topology` left 0 and its `views` 0 or 1.
/// `COMPUSHADY_ERROR_UNSUPPORTED` without `compushady_device_has_tessellation`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_tessellation_rasterizer(
    device: *const CompushadyDevice,
    vs_code: *const u8,
    vs_len: usize,
    vs_binary_type: u32,
    vs_entry_point: *const c_char,
    hs_code: *const u8,
    hs_len: usize,
    hs_binary_type: u32,
    hs_entry_point: *const c_char,
    ds_code: *const u8,
    ds_len: usize,
    ds_binary_type: u32,
    ds_entry_point: *const c_char,
    ps_code: *const u8,
    ps_len: usize,
    ps_binary_type: u32,
    ps_entry_point: *const c_char,
    control_points: u32,
    desc: *const CompushadyRasterizerDesc2,
    rasterizer: *mut *mut CompushadyRasterizer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let vs = unsafe { blob_arg(vs_code, vs_len, vs_binary_type, vs_entry_point)? };
        let hs = unsafe { blob_arg(hs_code, hs_len, hs_binary_type, hs_entry_point)? };
        let ds = unsafe { blob_arg(ds_code, ds_len, ds_binary_type, ds_entry_point)? };
        let ps = unsafe { blob_arg(ps_code, ps_len, ps_binary_type, ps_entry_point)? };
        let (x, extra) = unsafe { raster_desc2(desc)? };
        let r = unsafe { with_raster_desc(x, extra, |desc| d.0.create_tessellation_rasterizer(&vs, &hs, &ds, &ps, control_points, desc))? };
        unsafe { out(rasterizer, CompushadyRasterizer(r)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_free(rasterizer: *mut CompushadyRasterizer) {
    unsafe { free(rasterizer) }
}

/// Draw `vertices` vertices `instances` times. On D3D12 `SV_VertexID`/`SV_InstanceID` do not
/// include `first_vertex`/`first_instance` (on Vulkan, Metal and WebGPU they do).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_draw(
    rasterizer: *const CompushadyRasterizer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| unsafe { obj(rasterizer)? }.0.draw(vertex_count, instance_count, first_vertex, first_instance, unsafe { bytes_arg(push, push_len) }).check())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_draw_submit(
    rasterizer: *const CompushadyRasterizer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let f = unsafe { obj(rasterizer)? }
            .0
            .draw_submit(vertex_count, instance_count, first_vertex, first_instance, unsafe { bytes_arg(push, push_len) })
            .check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Clear the render targets to `color` (4 floats; NULL: transparent black) and depth to 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_clear(rasterizer: *const CompushadyRasterizer, color: *const f32) -> i32 {
    guard(|| {
        let color = if color.is_null() { [0.0; 4] } else { unsafe { *(color as *const [f32; 4]) } };
        unsafe { obj(rasterizer)? }.0.clear(color).check()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_clear_submit(rasterizer: *const CompushadyRasterizer, color: *const f32, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let color = if color.is_null() { [0.0; 4] } else { unsafe { *(color as *const [f32; 4]) } };
        let f = unsafe { obj(rasterizer)? }.0.clear_submit(color).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Rebind slot `index` of `class` (0 = CBV, 1 = SRV, 2 = UAV).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_bind(rasterizer: *const CompushadyRasterizer, class: u32, index: u32, resource: *const CompushadyResource) -> i32 {
    guard(|| {
        let (t, r) = unsafe { (obj(rasterizer)?, obj(resource)?) };
        match class {
            0 => t.0.bind_cbv(index, &r.0),
            1 => t.0.bind_srv(index, &r.0),
            2 => t.0.bind_uav(index, &r.0),
            _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid binding class {class}"))),
        }
        .check()
    })
}

// ---------------------------------------------------------------------------------------------
// Reflection: resources by name

/// One line per resource: "<class> <slot> <name>", class in cbv/srv/uav/sampler.
fn reflection_string(r: &cs::shaders::Reflection) -> String {
    r.bindings
        .iter()
        .map(|b| {
            let class = match b.class {
                cs::BindingClass::Cbv => "cbv",
                cs::BindingClass::Srv => "srv",
                cs::BindingClass::Uav => "uav",
                cs::BindingClass::Sampler => "sampler",
            };
            format!("{class} {} {}\n", b.slot, b.name)
        })
        .collect()
}

unsafe fn reflection_out(out_string: *mut *mut c_char, r: cs::Result<cs::shaders::Reflection>) -> Result<(), i32> {
    let r = r.map_err(fail_shader)?;
    let ptr = owned_string(reflection_string(&r));
    match unsafe { out_string.as_mut() } {
        Some(o) => {
            *o = ptr;
            Ok(())
        }
        None => {
            unsafe { compushady_string_free(ptr) };
            Err(set_error(COMPUSHADY_ERROR_VALUE, "NULL output pointer".into()))
        }
    }
}

/// The resources of HLSL source (`target` such as "cs_6_0" or "lib_6_3"); free the string
/// with `compushady_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_hlsl(source: *const c_char, entry_point: *const c_char, target: *const c_char, out_string: *mut *mut c_char) -> i32 {
    unsafe { compushady_reflect_hlsl_with(source, entry_point, target, ptr::null(), out_string) }
}

/// `compushady_reflect_hlsl` with compile options (`options` may be NULL: the defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_hlsl_with(
    source: *const c_char,
    entry_point: *const c_char,
    target: *const c_char,
    options: *const CompushadyCompileOptions,
    out_string: *mut *mut c_char,
) -> i32 {
    guard(|| {
        let (s, e, t) = unsafe { (str_arg(source)?, str_arg(entry_point)?, str_arg(target)?) };
        let o = unsafe { compile_options(options)? };
        unsafe { reflection_out(out_string, cs::shaders::reflect_hlsl_with(s, e, t, &o)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_wgsl(source: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let s = unsafe { str_arg(source)? };
        unsafe { reflection_out(out_string, cs::shaders::reflect_wgsl(s)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_glsl(source: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let s = unsafe { str_arg(source)? };
        unsafe { reflection_out(out_string, cs::shaders::reflect_glsl(s)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_spirv(code: *const u8, code_len: usize, out_string: *mut *mut c_char) -> i32 {
    guard(|| unsafe { reflection_out(out_string, cs::shaders::reflect_spirv(bytes_arg(code, code_len))) })
}

// Used view: the resources a shader uses, what a pipeline must be given (the functions above
// give the declared view, every declared one): of HLSL source, of WGSL/GLSL source for one
// entry point, of SPIR-V. Each `_used` function mirrors `compushady::shaders::reflect_*_used`.

/// `compushady_reflect_hlsl`, only the resources the shader uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_hlsl_used(source: *const c_char, entry_point: *const c_char, target: *const c_char, out_string: *mut *mut c_char) -> i32 {
    unsafe { compushady_reflect_hlsl_used_with(source, entry_point, target, ptr::null(), out_string) }
}

/// `compushady_reflect_hlsl_with`, only the resources the shader uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_hlsl_used_with(
    source: *const c_char,
    entry_point: *const c_char,
    target: *const c_char,
    options: *const CompushadyCompileOptions,
    out_string: *mut *mut c_char,
) -> i32 {
    guard(|| {
        let (s, e, t) = unsafe { (str_arg(source)?, str_arg(entry_point)?, str_arg(target)?) };
        let o = unsafe { compile_options(options)? };
        unsafe { reflection_out(out_string, cs::shaders::reflect_hlsl_used_with(s, e, t, &o)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_wgsl_used(source: *const c_char, entry_point: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        unsafe { reflection_out(out_string, cs::shaders::reflect_wgsl_used(s, e)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_glsl_used(source: *const c_char, entry_point: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        unsafe { reflection_out(out_string, cs::shaders::reflect_glsl_used(s, e)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_reflect_spirv_used(code: *const u8, code_len: usize, out_string: *mut *mut c_char) -> i32 {
    guard(|| unsafe { reflection_out(out_string, cs::shaders::reflect_spirv_used(bytes_arg(code, code_len))) })
}

// What a shader declares (`compushady::shaders::ShaderReflection`), as lines of text:
//
//   stage <vertex|hull|domain|geometry|pixel|compute|amplification|mesh|library>
//   entry <name>                                   (when known)
//   threads <x> <y> <z>                            (compute, amplification and mesh shaders)
//   resource <cbv|srv|uav|sampler> <slot> <count> <name>     (count 0: an unbounded array)
//   push <size> <name>                             (when the shader has push constants)
//   member <offset> <size> <type> <scalar> <scalar size> <components> <vectors> <stride> <name>
//
// `scalar` is float, int, uint or bool, or `-` (and zeros) for a member with no simple layout.

fn shader_reflection_string(r: &cs::shaders::ShaderReflection) -> String {
    use std::fmt::Write;
    let mut out = format!("stage {}\n", r.stage.name());
    if let Some(entry) = &r.entry_point {
        let _ = writeln!(out, "entry {entry}");
    }
    if let Some([x, y, z]) = r.thread_group_size {
        let _ = writeln!(out, "threads {x} {y} {z}");
    }
    for b in &r.resources {
        let class = match b.class {
            cs::BindingClass::Cbv => "cbv",
            cs::BindingClass::Srv => "srv",
            cs::BindingClass::Uav => "uav",
            cs::BindingClass::Sampler => "sampler",
        };
        let _ = writeln!(out, "resource {class} {} {} {}", b.slot, b.count, b.name);
    }
    if let Some(push) = &r.push_constants {
        let _ = writeln!(out, "push {} {}", push.size, push.name);
        for m in &push.members {
            let layout = match m.layout {
                Some(l) => {
                    let scalar = match l.scalar {
                        cs::shaders::ScalarKind::Float => "float",
                        cs::shaders::ScalarKind::Int => "int",
                        cs::shaders::ScalarKind::Uint => "uint",
                        cs::shaders::ScalarKind::Bool => "bool",
                    };
                    format!("{scalar} {} {} {} {}", l.scalar_size, l.components, l.vectors, l.stride)
                }
                None => "- 0 0 0 0".into(),
            };
            let _ = writeln!(out, "member {} {} {} {layout} {}", m.offset, m.size, m.ty.replace(' ', ""), m.name);
        }
    }
    out
}

unsafe fn shader_reflection_out(out_string: *mut *mut c_char, r: cs::Result<cs::shaders::ShaderReflection>) -> Result<(), i32> {
    let r = r.map_err(fail_shader)?;
    let ptr = owned_string(shader_reflection_string(&r));
    match unsafe { out_string.as_mut() } {
        Some(o) => {
            *o = ptr;
            Ok(())
        }
        None => {
            unsafe { compushady_string_free(ptr) };
            Err(set_error(COMPUSHADY_ERROR_VALUE, "NULL output pointer".into()))
        }
    }
}

/// What a compiled shader declares (the text above; free it with `compushady_string_free`).
/// SPIR-V and DXIL only: DXIL gives no push constants (they are one more cbv) and libraries
/// are not reflected; other formats are `COMPUSHADY_ERROR_UNSUPPORTED`. The functions taking
/// the source reflect every format the same way, at compushady's slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_reflection(shader: *const CompushadyShader, out_string: *mut *mut c_char) -> i32 {
    guard(|| unsafe { shader_reflection_out(out_string, obj(shader)?.blob.shader_reflection()) })
}

/// `compushady_shader_reflection` for the bytes of a shader (`entry_point` may be NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_reflection_blob(code: *const u8, code_len: usize, binary_type: u32, entry_point: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| unsafe {
        let blob = blob_arg(code, code_len, binary_type, entry_point)?;
        shader_reflection_out(out_string, blob.shader_reflection())
    })
}

/// What HLSL source declares, push constants and their members included (`options` may be
/// NULL: the defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_reflection_hlsl(
    source: *const c_char,
    entry_point: *const c_char,
    target: *const c_char,
    options: *const CompushadyCompileOptions,
    out_string: *mut *mut c_char,
) -> i32 {
    guard(|| {
        let (s, e, t) = unsafe { (str_arg(source)?, str_arg(entry_point)?, str_arg(target)?) };
        let o = unsafe { compile_options(options)? };
        unsafe { shader_reflection_out(out_string, cs::shaders::hlsl_with(s, e, t, o).shader_reflection().map(|r| (*r).clone())) }
    })
}

/// What `entry_point` of WGSL source declares.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_reflection_wgsl(source: *const c_char, entry_point: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        unsafe { shader_reflection_out(out_string, cs::shaders::wgsl(s, e).shader_reflection().map(|r| (*r).clone())) }
    })
}

/// What `entry_point` of GLSL compute shader source declares.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_shader_reflection_glsl(source: *const c_char, entry_point: *const c_char, out_string: *mut *mut c_char) -> i32 {
    guard(|| {
        let (s, e) = unsafe { (str_arg(source)?, str_arg(entry_point)?) };
        unsafe { shader_reflection_out(out_string, cs::shaders::glsl(s, e).shader_reflection().map(|r| (*r).clone())) }
    })
}

/// A shader blob with its threadgroup size (`workgroup_size`: 3 x u32, may be NULL; Metal needs
/// it for amplification and mesh shaders, as for compute).
unsafe fn blob_with_size(code: *const u8, code_len: usize, binary_type: u32, entry_point: *const c_char, workgroup_size: *const u32) -> Result<cs::ShaderBlob, i32> {
    let mut blob = unsafe { blob_arg(code, code_len, binary_type, entry_point)? };
    if !workgroup_size.is_null() {
        let w = unsafe { slice::from_raw_parts(workgroup_size, 3) };
        blob.workgroup_size = [w[0], w[1], w[2]];
    }
    Ok(blob)
}

/// Create a mesh pipeline from an optional amplification shader (`as_code` NULL: none), a mesh
/// shader and a pixel shader blob; targets and bindings as `compushady_device_create_rasterizer`. Draw with
/// `compushady_rasterizer_dispatch_mesh`. COMPUSHADY_ERROR_UNSUPPORTED without mesh shaders.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_mesh_rasterizer(
    device: *const CompushadyDevice,
    as_code: *const u8,
    as_len: usize,
    as_binary_type: u32,
    as_entry_point: *const c_char,
    as_workgroup_size: *const u32,
    ms_code: *const u8,
    ms_len: usize,
    ms_binary_type: u32,
    ms_entry_point: *const c_char,
    ms_workgroup_size: *const u32,
    ps_code: *const u8,
    ps_len: usize,
    ps_binary_type: u32,
    ps_entry_point: *const c_char,
    rtv: *const *const CompushadyResource,
    rtv_count: u32,
    dsv: *const CompushadyResource,
    cbv: *const *const CompushadyResource,
    cbv_count: u32,
    srv: *const *const CompushadyResource,
    srv_count: u32,
    uav: *const *const CompushadyResource,
    uav_count: u32,
    samplers: *const *const CompushadySampler,
    samplers_count: u32,
    push_size: u32,
    wireframe: u32,
    ccw: u32,
    bindless: u32,
    descriptor_heap: *const CompushadyDescriptorHeap,
    rasterizer: *mut *mut CompushadyRasterizer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let amplification = if as_code.is_null() {
            None
        } else {
            Some(unsafe { blob_with_size(as_code, as_len, as_binary_type, as_entry_point, as_workgroup_size)? })
        };
        let ms = unsafe { blob_with_size(ms_code, ms_len, ms_binary_type, ms_entry_point, ms_workgroup_size)? };
        let ps = unsafe { blob_arg(ps_code, ps_len, ps_binary_type, ps_entry_point)? };
        let lists = unsafe { RasterizerLists::new(rtv, rtv_count, dsv, cbv, cbv_count, srv, srv_count, uav, uav_count, samplers, samplers_count, descriptor_heap)? };
        let r = d
            .0
            .create_mesh_rasterizer(amplification.as_ref().map(|a| a as &dyn cs::ShaderSource), &ms, &ps, lists.desc(push_size, wireframe, ccw, bindless))
            .check()?;
        unsafe { out(rasterizer, CompushadyRasterizer(r)) }
    })
}

/// `compushady_device_create_mesh_rasterizer` with targets, bindings and raster state in a
/// size-prefixed `desc` (NULL: all zero), as `compushady_device_create_rasterizer3`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_mesh_rasterizer2(
    device: *const CompushadyDevice,
    as_code: *const u8,
    as_len: usize,
    as_binary_type: u32,
    as_entry_point: *const c_char,
    as_workgroup_size: *const u32,
    ms_code: *const u8,
    ms_len: usize,
    ms_binary_type: u32,
    ms_entry_point: *const c_char,
    ms_workgroup_size: *const u32,
    ps_code: *const u8,
    ps_len: usize,
    ps_binary_type: u32,
    ps_entry_point: *const c_char,
    desc: *const CompushadyRasterizerDesc2,
    rasterizer: *mut *mut CompushadyRasterizer,
) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let amplification = if as_code.is_null() {
            None
        } else {
            Some(unsafe { blob_with_size(as_code, as_len, as_binary_type, as_entry_point, as_workgroup_size)? })
        };
        let ms = unsafe { blob_with_size(ms_code, ms_len, ms_binary_type, ms_entry_point, ms_workgroup_size)? };
        let ps = unsafe { blob_arg(ps_code, ps_len, ps_binary_type, ps_entry_point)? };
        let (x, dynamic_cbv) = unsafe { raster_desc2(desc)? };
        let r = unsafe { with_raster_desc(x, dynamic_cbv, |desc| d.0.create_mesh_rasterizer(amplification.as_ref().map(|a| a as &dyn cs::ShaderSource), &ms, &ps, desc))? };
        unsafe { out(rasterizer, CompushadyRasterizer(r)) }
    })
}

/// Limits of mesh pipelines (`compushady_device_mesh_shader_limits`).
#[repr(C)]
pub struct CompushadyMeshShaderLimits {
    pub max_threads_per_group: u32,
    pub max_output_vertices: u32,
    pub max_output_primitives: u32,
    pub max_payload_size: u32,
    pub max_groups_per_dimension: [u32; 3],
    pub max_groups_total: u32,
    /// 1 when indirect mesh dispatches take a count buffer.
    pub indirect_count: u32,
}

/// Mesh pipeline limits of the device; COMPUSHADY_ERROR_UNSUPPORTED without mesh shaders.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_mesh_shader_limits(device: *const CompushadyDevice, limits: *mut CompushadyMeshShaderLimits) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let l = d.0.mesh_shader_limits().ok_or_else(|| set_error(COMPUSHADY_ERROR_UNSUPPORTED, format!("mesh shaders on {}", d.0.info().name)))?;
        let out = unsafe { limits.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "limits is NULL".into()))?;
        *out = CompushadyMeshShaderLimits {
            max_threads_per_group: l.max_threads_per_group,
            max_output_vertices: l.max_output_vertices,
            max_output_primitives: l.max_output_primitives,
            max_payload_size: l.max_payload_size,
            max_groups_per_dimension: l.max_groups_per_dimension,
            max_groups_total: l.max_groups_total,
            indirect_count: l.indirect_count as u32,
        };
        Ok(())
    })
}

/// What variable rate shading can do (`compushady_device_shading_rate_limits`).
#[repr(C)]
pub struct CompushadyShadingRateLimits {
    /// Bit `rate` of each supported shading rate (0: 1x1, 1: 1x2, 2: 2x1, 3: 2x2, 4: 2x4,
    /// 5: 4x2, 6: 4x4).
    pub rates: u32,
    /// 1 when shading rate images are supported.
    pub image: u32,
    /// Pixels per side of the tile one byte of a shading rate image covers (0 without images).
    pub image_tile_size: u32,
}

fn shading_rate(rate: u32) -> Result<cs::ShadingRate, i32> {
    cs::ShadingRate::ALL.get(rate as usize).copied().ok_or_else(|| value_error(format!("invalid shading rate {rate} (0: 1x1, 1: 1x2, 2: 2x1, 3: 2x2, 4: 2x4, 5: 4x2, 6: 4x4)")))
}

/// 1 when draws take a shading rate (`Capabilities::shading_rate`): D3D12 and Vulkan devices
/// with variable rate shading.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_shading_rate(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().shading_rate) as u32
}

/// The most views one draw renders to (`Capabilities::max_views`: a render pass on 2D array
/// targets, one slice per view, and a pipeline with `CompushadyRasterizerDesc2.views`); 0: none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_max_views(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.map_or(0, |d| d.0.capabilities().max_views)
}

/// 1 when render passes take a shading rate image (`Capabilities::shading_rate_image`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_shading_rate_image(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().shading_rate_image) as u32
}

/// The shading rates of the device and its shading rate images; COMPUSHADY_ERROR_UNSUPPORTED
/// without variable rate shading.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_shading_rate_limits(device: *const CompushadyDevice, limits: *mut CompushadyShadingRateLimits) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let l = d.0.shading_rate_limits().ok_or_else(|| set_error(COMPUSHADY_ERROR_UNSUPPORTED, format!("variable rate shading on {}", d.0.info().name)))?;
        let out = unsafe { limits.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "limits is NULL".into()))?;
        *out = CompushadyShadingRateLimits { rates: l.rates, image: l.image as u32, image_tile_size: l.image_tile_size };
        Ok(())
    })
}

/// The byte that stands for `rate` in a shading rate image (0xff for an invalid rate): the same
/// on D3D12 and Vulkan.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_shading_rate_image_value(rate: u32) -> u32 {
    cs::ShadingRate::ALL.get(rate as usize).map_or(0xff, |r| r.image_value() as u32)
}

/// A shading rate image for render targets of `target_width` x `target_height` pixels: an
/// R8_UINT 2D texture of one byte per tile (`compushady_shading_rate_image_value`), to write
/// like any texture and bind with `compushady_command_list_set_shading_rate_image`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_shading_rate_image(device: *const CompushadyDevice, target_width: u32, target_height: u32, resource: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let r = d.0.create_shading_rate_image(target_width, target_height).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// Write `count` rates (one byte each, 0..=6 as in `CompushadyShadingRateLimits::rates`) into
/// a shading rate image: one per tile, row by row.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_upload_shading_rates(device: *const CompushadyDevice, image: *const CompushadyResource, rates: *const u8, count: usize) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let image = unsafe { obj(image)? };
        let rates = unsafe { bytes_arg(rates, count) }.iter().map(|r| shading_rate(*r as u32)).collect::<Result<Vec<_>, i32>>()?;
        d.0.upload_shading_rates(&image.0, &rates).check()
    })
}

/// `compushady_rasterizer_draw` at shading rate `rate`, or, with a non-NULL `image` (a shading
/// rate image of the pipeline's targets), at the image's rate per tile (`rate` is then
/// ignored). `fence` may be NULL: then it waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_draw_shaded(
    rasterizer: *const CompushadyRasterizer,
    rate: u32,
    image: *const CompushadyResource,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let shading = match unsafe { image.as_ref() } {
            Some(image) => cs::Shading::Image(&image.0),
            None => cs::Shading::Rate(shading_rate(rate)?),
        };
        let push = unsafe { bytes_arg(push, push_len) };
        if fence.is_null() {
            return r.0.draw_shaded(shading, vertex_count, instance_count, first_vertex, first_instance, push).check();
        }
        let f = r.0.draw_shaded_submit(shading, vertex_count, instance_count, first_vertex, first_instance, push).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Shade the following draws of the open pass at `rate` (0..=6).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_shading_rate(list: *mut CompushadyCommandList, rate: u32) -> i32 {
    guard(|| {
        let rate = shading_rate(rate)?;
        unsafe { with_list(list, |l| l.set_shading_rate(rate).check()) }
    })
}

/// Shade every draw of the open pass at the rates of `image` (once per pass, before its draws).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_shading_rate_image(list: *mut CompushadyCommandList, image: *const CompushadyResource) -> i32 {
    guard(|| {
        let image = unsafe { obj(image)? };
        unsafe { with_list(list, |l| l.set_shading_rate_image(&image.0).check()) }
    })
}

/// 1 when pipelines can clamp depth instead of clipping at the near and far planes
/// (`CompushadyRasterizerDesc2.depth_clamp`, `Capabilities::depth_clamp`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_depth_clamp(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().depth_clamp) as u32
}

/// 1 when pipelines can draw every pixel a triangle touches
/// (`CompushadyRasterizerDesc2.conservative`, `Capabilities::conservative_rasterization`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_conservative_rasterization(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().conservative_rasterization) as u32
}

/// 1 when the device has the depth bounds test (`CompushadyRasterizerDesc2.depth_bounds`,
/// `Capabilities::depth_bounds`): D3D12 and Vulkan devices with it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_depth_bounds(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().depth_bounds) as u32
}

/// The range of the depth bounds test for the following draws of the open pass (pipelines with
/// `depth_bounds`): `0 <= min <= max <= 1`. Every pass opens at 0..1.
/// `COMPUSHADY_ERROR_UNSUPPORTED` without `compushady_device_has_depth_bounds`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_depth_bounds(list: *mut CompushadyCommandList, min: f32, max: f32) -> i32 {
    guard(|| unsafe { with_list(list, |l| l.set_depth_bounds(min, max).check()) })
}

// ---------------------------------------------------------------------------------------------
// Mip generation and block compression

/// Fill every mip of `texture` below the first from the one above it, each texel the linear
/// average of the texels it covers: 2D textures of one sample (arrays and cubes slice by
/// slice) in a format the device draws into and filters; depth, integer and compressed formats
/// are a value error. `fence` may be NULL: then it waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_generate_mips(texture: *const CompushadyResource, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let t = unsafe { obj(texture)? };
        if fence.is_null() {
            return t.0.generate_mips().check();
        }
        let f = t.0.generate_mips_submit().check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Record `compushady_resource_generate_mips` in `list`: a texture drawn earlier in the list
/// gets its mips in the same submit. Outside render passes; not on reusable lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_generate_mips(list: *mut CompushadyCommandList, texture: *const CompushadyResource) -> i32 {
    guard(|| {
        let t = unsafe { obj(texture)? };
        unsafe { with_list(list, |l| l.generate_mips(&t.0).check()) }
    })
}

/// A block-compressed copy of `src`, encoded on the GPU: a new texture of `format` (BC1, BC3,
/// BC7 or ASTC 4x4, UNORM or SRGB, BC4 or BC5 UNORM) with the size, mips and slices of `src`,
/// a 2D texture of one sample that shaders read as floats. Fast encoders: BC7 mode 6 only,
/// ASTC one partition. `COMPUSHADY_ERROR_UNSUPPORTED` for a format the device lacks, or a
/// library built without naga. Waits for the result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_compress_texture(device: *const CompushadyDevice, src: *const CompushadyResource, format: u32, resource: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let (d, src) = unsafe { (obj(device)?, obj(src)?) };
        let r = d.0.compress_texture(&src.0, cs::Format(format)).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

// ---------------------------------------------------------------------------------------------
// Occlusion and pipeline statistics queries

/// `compushady_device_create_queries`: the samples of the draws that passed the depth and
/// stencil tests, one little-endian u64 a query.
pub const COMPUSHADY_QUERY_OCCLUSION: u32 = 0;
/// `compushady_device_create_queries`: what the pipeline ran for the draws, 88 bytes a query:
/// eleven little-endian u64 (input vertices, input primitives, vertex invocations, geometry
/// invocations, geometry primitives, clip invocations, clip primitives, pixel invocations,
/// hull invocations, domain invocations, compute invocations).
pub const COMPUSHADY_QUERY_PIPELINE_STATISTICS: u32 = 1;

pub struct CompushadyQueries(cs::Queries);

fn query_kind(kind: u32) -> Result<cs::QueryKind, i32> {
    match kind {
        COMPUSHADY_QUERY_OCCLUSION => Ok(cs::QueryKind::Occlusion),
        COMPUSHADY_QUERY_PIPELINE_STATISTICS => Ok(cs::QueryKind::PipelineStatistics),
        _ => Err(value_error(format!("invalid query kind {kind} (0 occlusion, 1 pipeline statistics)"))),
    }
}

/// 1 when the device has occlusion queries (`Capabilities::occlusion_queries`): D3D12, Vulkan and Metal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_occlusion_queries(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().occlusion_queries) as u32
}

/// 1 when the device has pipeline statistics queries (`Capabilities::pipeline_statistics`):
/// D3D12, and Vulkan with `pipelineStatisticsQuery`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_pipeline_statistics(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().pipeline_statistics) as u32
}

/// `count` queries of `kind` (`COMPUSHADY_QUERY_*`); `COMPUSHADY_ERROR_UNSUPPORTED` where the
/// device has none of that kind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_queries(device: *const CompushadyDevice, kind: u32, count: u32, out_queries: *mut *mut CompushadyQueries) -> i32 {
    guard(|| {
        let q = unsafe { obj(device)? }.0.create_queries(query_kind(kind)?, count).check()?;
        unsafe { out(out_queries, CompushadyQueries(q)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queries_free(queries: *mut CompushadyQueries) {
    unsafe { free(queries) }
}

/// Bytes one query of `kind` resolves to (8, or 88 for pipeline statistics); 0 for an invalid kind.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_query_result_size(kind: u32) -> u64 {
    match kind {
        COMPUSHADY_QUERY_OCCLUSION => cs::QueryKind::Occlusion.result_size(),
        COMPUSHADY_QUERY_PIPELINE_STATISTICS => cs::QueryKind::PipelineStatistics.result_size(),
        _ => 0,
    }
}

/// Count the following draws of the open render pass into query `index`, until
/// `compushady_command_list_end_query`. One query of a kind is open at a time, and a query is
/// begun once in a pass. Not in multiview passes (`COMPUSHADY_ERROR_UNSUPPORTED`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_begin_query(list: *mut CompushadyCommandList, queries: *const CompushadyQueries, index: u32) -> i32 {
    guard(|| {
        let q = unsafe { obj(queries)? };
        unsafe { with_list(list, |l| l.begin_query(&q.0, index).check()) }
    })
}

/// Stop counting into query `index` (open in this render pass).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_end_query(list: *mut CompushadyCommandList, queries: *const CompushadyQueries, index: u32) -> i32 {
    guard(|| {
        let q = unsafe { obj(queries)? };
        unsafe { with_list(list, |l| l.end_query(&q.0, index).check()) }
    })
}

/// Write the results of queries `start..end` into `buffer` at `offset` (a multiple of 8),
/// `compushady_query_result_size` bytes each. Outside render passes, on a main list; every
/// query of the range was ended in this list or in a submitted one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_resolve_queries(
    list: *mut CompushadyCommandList,
    queries: *const CompushadyQueries,
    start: u32,
    end: u32,
    buffer: *const CompushadyResource,
    offset: u64,
) -> i32 {
    guard(|| {
        let q = unsafe { obj(queries)? };
        let b = unsafe { obj(buffer)? };
        unsafe { with_list(list, |l| l.resolve_queries(&q.0, start..end, &b.0, offset).check()) }
    })
}

// ---------------------------------------------------------------------------------------------
// Fragment density maps (foveated rendering)

/// What fragment density maps can do (`compushady_device_density_map_limits`).
#[repr(C)]
pub struct CompushadyDensityMapLimits {
    /// The smallest region of the targets a texel of a map may cover, in pixels.
    pub min_texel_width: u32,
    pub min_texel_height: u32,
    /// The largest region of the targets a texel of a map may cover.
    pub max_texel_width: u32,
    pub max_texel_height: u32,
    /// 1 when any texture can be a target of a pass with a density map; 0: the targets are
    /// subsampled textures (`COMPUSHADY_RESOURCE_SUBSAMPLED`).
    pub plain_targets: u32,
}

/// 1 when the device has fragment density maps (`Capabilities::density_map`): Vulkan with
/// `VK_EXT_fragment_density_map`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_density_map(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().density_map) as u32
}

/// The density map limits of the device; COMPUSHADY_ERROR_UNSUPPORTED without density maps.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_density_map_limits(device: *const CompushadyDevice, limits: *mut CompushadyDensityMapLimits) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let l = d.0.density_map_limits().ok_or_else(|| set_error(COMPUSHADY_ERROR_UNSUPPORTED, format!("fragment density maps on {}", d.0.info().name)))?;
        let out = unsafe { limits.as_mut() }.ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "limits is NULL".into()))?;
        *out = CompushadyDensityMapLimits {
            min_texel_width: l.min_texel_size.0,
            min_texel_height: l.min_texel_size.1,
            max_texel_width: l.max_texel_size.0,
            max_texel_height: l.max_texel_size.1,
            plain_targets: l.plain_targets as u32,
        };
        Ok(())
    })
}

/// A density map of `width` x `height` texels: an R8G8_UNORM 2D texture (red the horizontal
/// density of a region, green the vertical one, 255 full resolution) that render passes take
/// with `compushady_command_list_set_density_map`. It starts undefined.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_density_map(device: *const CompushadyDevice, width: u32, height: u32, resource: *mut *mut CompushadyResource) -> i32 {
    unsafe { compushady_device_create_density_map_array(device, width, height, 1, resource) }
}

/// `compushady_device_create_density_map` with `slices` layers: each view of a multiview pass
/// has the densities of its layer (a map of one layer gives them to every view).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_density_map_array(device: *const CompushadyDevice, width: u32, height: u32, slices: u32, resource: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let r = d.0.create_density_map_array(width, height, slices).check()?;
        unsafe { out(resource, CompushadyResource(r)) }
    })
}

/// Write `count` densities into a density map and wait: `densities` holds `count` pairs of
/// floats (across, down), one per texel, row by row from the top left, each from just above 0
/// (coarsest) to 1 (every pixel); the layers of a map with several follow one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_upload_densities(device: *const CompushadyDevice, map: *const CompushadyResource, densities: *const f32, count: usize) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let map = unsafe { obj(map)? };
        let densities: &[[f32; 2]] = if densities.is_null() || count == 0 { &[] } else { unsafe { slice::from_raw_parts(densities as *const [f32; 2], count) } };
        d.0.upload_densities(&map.0, densities).check()
    })
}

/// Shade the open render pass by a density map: once in a pass, before its draws, whose
/// pipelines all have `CompushadyRasterizerDesc2.density_map`. The map covers the whole of the
/// targets, and its contents are read when the pass is recorded
/// (`compushady_command_list_end_render`): they are there by then.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_density_map(list: *mut CompushadyCommandList, map: *const CompushadyResource) -> i32 {
    guard(|| {
        let map = unsafe { obj(map)? };
        unsafe { with_list(list, |l| l.set_density_map(&map.0).check()) }
    })
}

/// Run an `x * y * z` grid of amplification (or mesh) thread groups. `fence` may be NULL: then it waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_dispatch_mesh(
    rasterizer: *const CompushadyRasterizer,
    x: u32,
    y: u32,
    z: u32,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let push = unsafe { bytes_arg(push, push_len) };
        if fence.is_null() {
            r.0.dispatch_mesh(x, y, z, push).check()
        } else {
            let f = r.0.dispatch_mesh_submit(x, y, z, push).check()?;
            unsafe { out(fence, CompushadyFence(f)) }
        }
    })
}

/// Mesh dispatches with thread group counts in `args` (3 x u32 per dispatch) at `offset`,
/// `draw_count` of them `stride` bytes apart; `count` (may be NULL) holds the actual number (u32 at
/// `count_offset`). `fence` may be NULL: then it waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_dispatch_mesh_indirect(
    rasterizer: *const CompushadyRasterizer,
    args: *const CompushadyResource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: *const CompushadyResource,
    count_offset: u64,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let a = unsafe { obj(args)? };
        let c = if count.is_null() { None } else { Some((&unsafe { obj(count)? }.0, count_offset)) };
        let indirect = cs::DispatchMeshIndirect { args: &a.0, offset, draw_count, stride, count: c };
        let push = unsafe { bytes_arg(push, push_len) };
        if fence.is_null() {
            r.0.dispatch_mesh_indirect(indirect, push).check()
        } else {
            let f = r.0.dispatch_mesh_indirect_submit(indirect, push).check()?;
            unsafe { out(fence, CompushadyFence(f)) }
        }
    })
}

/// Draw with arguments in `args` (4 x u32 per draw: vertex count, instance count, first vertex,
/// first instance) at `offset`, `draw_count` draws `stride` bytes apart; `count` (may be NULL)
/// holds the actual number of draws (u32 at `count_offset`). `fence` may be NULL: then it waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_draw_indirect(
    rasterizer: *const CompushadyRasterizer,
    args: *const CompushadyResource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: *const CompushadyResource,
    count_offset: u64,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let a = unsafe { obj(args)? };
        let c = if count.is_null() { None } else { Some((&unsafe { obj(count)? }.0, count_offset)) };
        let indirect = cs::DrawIndirect { args: &a.0, offset, draw_count, stride, count: c };
        let push = unsafe { bytes_arg(push, push_len) };
        if fence.is_null() {
            r.0.draw_indirect(indirect, push).check()
        } else {
            let f = r.0.draw_indirect_submit(indirect, push).check()?;
            unsafe { out(fence, CompushadyFence(f)) }
        }
    })
}

/// Draw `indices` indices of `buffer` from byte `offset` (`format` 0 = u16, 1 = u32), starting
/// at index `first_index`, into the pipeline's targets, which keep their contents, and wait.
/// On D3D12 `SV_VertexID` does not include `base_vertex` (on Vulkan, Metal and WebGPU it does).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_draw_indexed(
    rasterizer: *const CompushadyRasterizer,
    buffer: *const CompushadyResource,
    offset: u64,
    format: u32,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let (r, b) = unsafe { (obj(rasterizer)?, obj(buffer)?) };
        r.0.draw_indexed(&b.0, offset, index_format(format)?, indices, instances, first_index, base_vertex, first_instance, unsafe { bytes_arg(push, push_len) }).check()
    })
}

/// Indexed draws into the pipeline's targets (which keep their contents) with the indices of
/// `buffer` from byte `index_offset` (`format` 0 = u16, 1 = u32) and arguments in `args` (5 x u32
/// per draw: index count, instance count, first index, base vertex, first instance) at `offset`,
/// `draw_count` draws `stride` (at least 20) bytes apart; `count` (may be NULL) holds the actual
/// number of draws (u32 at `count_offset`). `fence` may be NULL: then it waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_rasterizer_draw_indexed_indirect(
    rasterizer: *const CompushadyRasterizer,
    buffer: *const CompushadyResource,
    index_offset: u64,
    format: u32,
    args: *const CompushadyResource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: *const CompushadyResource,
    count_offset: u64,
    push: *const u8,
    push_len: usize,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let (r, b, a) = unsafe { (obj(rasterizer)?, obj(buffer)?, obj(args)?) };
        let c = if count.is_null() { None } else { Some((&unsafe { obj(count)? }.0, count_offset)) };
        let indirect = cs::DrawIndirect { args: &a.0, offset, draw_count, stride, count: c };
        let (format, push) = (index_format(format)?, unsafe { bytes_arg(push, push_len) });
        if fence.is_null() {
            r.0.draw_indexed_indirect(&b.0, index_offset, format, indirect, push).check()
        } else {
            let f = r.0.draw_indexed_indirect_submit(&b.0, index_offset, format, indirect, push).check()?;
            unsafe { out(fence, CompushadyFence(f)) }
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Mipmaps

/// Row pitch and size of mip level `mip` when copied to a buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_mip_layout(resource: *const CompushadyResource, mip: u32, row_pitch: *mut u32, size: *mut u64) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        if mip >= r.0.mips() {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid mip level {mip} (the resource has {})", r.0.mips())));
        }
        unsafe {
            if let Some(p) = row_pitch.as_mut() {
                *p = r.0.mip_row_pitch(mip);
            }
            if let Some(s) = size.as_mut() {
                *s = r.0.mip_size(mip);
            }
        }
        Ok(())
    })
}

/// A view: mips `mip_start..mip_start + mip_count` and slices `slice_start..slice_start +
/// slice_count` (a count of 0 reaches the last one), in `format` (0: the texture's or the
/// plane's), of `plane` (0 All, 1 Depth, 2 Stencil, 3 Y, 4 Uv). `array`: 0 = an array view iff
/// more than one slice, 1 = always an array view, 2 = never; plus `COMPUSHADY_VIEW_CUBE` (0x10)
/// for a cube view (`TextureCube`, a cube array when it shows several cubes).
#[repr(C)]
pub struct CompushadyViewDesc {
    pub mip_start: u32,
    pub mip_count: u32,
    pub slice_start: u32,
    pub slice_count: u32,
    pub format: u32,
    pub plane: u32,
    pub array: u32,
}

/// `CompushadyViewDesc::array` flag of a cube view.
pub const COMPUSHADY_VIEW_CUBE: u32 = 0x10;

fn plane(v: u32) -> Result<cs::Plane, i32> {
    cs::Plane::from_u32(v).ok_or_else(|| value_error(format!("invalid plane {v} (0 All, 1 Depth, 2 Stencil, 3 Y, 4 Uv)")))
}

/// A view of a texture (`desc` NULL: all of it); free it with `compushady_resource_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_texture_view(resource: *const CompushadyResource, desc: *const CompushadyViewDesc, view: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let mut v = cs::ViewDesc::new();
        if let Some(d) = unsafe { desc.as_ref() } {
            let end = |start: u32, count: u32, what: &str| if count == 0 { Ok(u32::MAX) } else { start.checked_add(count).ok_or_else(|| value_error(format!("the view {what} range overflows ({start} + {count})"))) };
            v = v
                .with_mips(d.mip_start..end(d.mip_start, d.mip_count, "mip")?)
                .with_slices(d.slice_start..end(d.slice_start, d.slice_count, "slice")?)
                .with_plane(plane(d.plane)?);
            if d.format != 0 {
                v = v.with_format(cs::Format(d.format));
            }
            match d.array & !COMPUSHADY_VIEW_CUBE {
                0 => {}
                1 => v = v.with_array(true),
                2 => v = v.with_array(false),
                a => return Err(value_error(format!("invalid array {a} (0 auto, 1 array, 2 not an array, plus 0x10 for a cube view)"))),
            }
            v = v.with_cube(d.array & COMPUSHADY_VIEW_CUBE != 0);
        }
        let t = r.0.view(&v).check()?;
        unsafe { out(view, CompushadyResource(t)) }
    })
}

/// A range view of a buffer (`compushady_buffer_view`). Set `struct_size` to
/// `sizeof(CompushadyBufferViewDesc)`.
#[repr(C)]
pub struct CompushadyBufferViewDesc {
    pub struct_size: usize,
    /// Byte offset in the buffer: a multiple of `compushady_device_min_buffer_view_offset_alignment`
    /// and of the element size, and of 256 to be bound as a CBV.
    pub offset: u64,
    /// Bytes the view shows; 0: to the end of the buffer.
    pub size: u64,
    /// Element size of a structured view; 0: the buffer's.
    pub stride: u32,
    /// Texel format of a typed view; 0: the buffer's.
    pub format: u32,
}

/// A range view of a buffer (`desc` NULL: all of it), bound like a buffer in slots and
/// descriptor heaps; free it with `compushady_resource_free`. It keeps the buffer alive and
/// cannot be copied, mapped or used as indirect arguments, index buffer or acceleration
/// structure input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_buffer_view(resource: *const CompushadyResource, desc: *const CompushadyBufferViewDesc, view: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let v = match unsafe { sized(desc, "CompushadyBufferViewDesc")? } {
            None => cs::BufferViewDesc::default(),
            Some(d) => cs::BufferViewDesc { offset: d.offset, size: d.size, stride: d.stride, format: if d.format == 0 { None } else { Some(cs::Format(d.format)) } },
        };
        let b = r.0.buffer_view(&v).check()?;
        unsafe { out(view, CompushadyResource(b)) }
    })
}

#[repr(C)]
pub struct CompushadyFormatCaps {
    pub sampled: u32,
    pub filterable: u32,
    pub storage: u32,
    pub storage_read_write: u32,
    pub render: u32,
    pub blend: u32,
    pub depth: u32,
    pub copy: u32,
}

/// What `format` can do on `device` (all zero for unknown or unsupported formats).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_format_caps(device: *const CompushadyDevice, format: u32, caps: *mut CompushadyFormatCaps) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let dst = unsafe { caps.as_mut() }.ok_or_else(|| value_error("NULL caps".into()))?;
        let c = d.0.format_caps(cs::Format(format));
        *dst = CompushadyFormatCaps {
            sampled: c.sampled as u32,
            filterable: c.filterable as u32,
            storage: c.storage as u32,
            storage_read_write: c.storage_read_write as u32,
            render: c.render as u32,
            blend: c.blend as u32,
            depth: c.depth as u32,
            copy: c.copy as u32,
        };
        Ok(())
    })
}

#[repr(C)]
pub struct CompushadySubresourceLayout {
    pub width: u32,
    pub height: u32,
    pub blocks_wide: u32,
    pub blocks_high: u32,
    pub block_size: u32,
    pub row_pitch: u32,
    pub size: u64,
}

/// The layout of one mip and plane of a texture in a buffer (`copy_to` with that mip and plane).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_texture_plane_layout(resource: *const CompushadyResource, mip: u32, plane_id: u32, layout: *mut CompushadySubresourceLayout) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let dst = unsafe { layout.as_mut() }.ok_or_else(|| value_error("NULL layout".into()))?;
        let l = r.0.plane_layout(mip, plane(plane_id)?).check()?;
        *dst = CompushadySubresourceLayout {
            width: l.width,
            height: l.height,
            blocks_wide: l.blocks_wide,
            blocks_high: l.blocks_high,
            block_size: l.block_size,
            row_pitch: l.row_pitch,
            size: l.size,
        };
        Ok(())
    })
}

/// A view of mip level `mip` of a texture (to bind as SRV, UAV or render target); free it with
/// `compushady_resource_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_mip_view(resource: *const CompushadyResource, mip: u32, view: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let v = unsafe { obj(resource)? }.0.mip_view(mip).check()?;
        unsafe { out(view, CompushadyResource(v)) }
    })
}

// ---------------------------------------------------------------------------------------------
// Batched tile mappings

/// Map (or unmap, NULL heap) `count` tiles of a sparse resource in one queue operation:
/// arrays of x, y, z, slice, heap and heap byte offset. With `fence` NULL it waits, otherwise
/// it returns a fence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_bind_tiles(
    resource: *const CompushadyResource,
    count: u32,
    xs: *const u32,
    ys: *const u32,
    zs: *const u32,
    slices: *const u32,
    heaps: *const *const CompushadyHeap,
    offsets: *const u64,
    fence: *mut *mut CompushadyFence,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(resource)? };
        let n = count as usize;
        if n > 0 && (xs.is_null() || ys.is_null() || zs.is_null() || slices.is_null() || heaps.is_null() || offsets.is_null()) {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL tile array".into()));
        }
        let at = |p: *const u32, i: usize| unsafe { *p.add(i) };
        let mut tiles = Vec::with_capacity(n);
        for i in 0..n {
            let heap = unsafe { *heaps.add(i) };
            let heap = if heap.is_null() { None } else { Some((&unsafe { obj(heap)? }.0, unsafe { *offsets.add(i) })) };
            tiles.push(cs::TileMapping { x: at(xs, i), y: at(ys, i), z: at(zs, i), slice: at(slices, i), heap });
        }
        if fence.is_null() {
            r.0.bind_tiles(&tiles).check()
        } else {
            let f = r.0.bind_tiles_submit(&tiles).check()?;
            unsafe { out(fence, CompushadyFence(f)) }
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Descriptor heaps (modern bindless)

pub struct CompushadyDescriptorHeap(cs::DescriptorHeap);

/// An optional descriptor heap argument (NULL: none).
unsafe fn descriptor_heap_arg<'a>(heap: *const CompushadyDescriptorHeap) -> Result<Option<&'a cs::DescriptorHeap>, i32> {
    if heap.is_null() { Ok(None) } else { Ok(Some(&unsafe { obj(heap)? }.0)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_descriptor_heap(device: *const CompushadyDevice, resources: u32, samplers: u32, heap: *mut *mut CompushadyDescriptorHeap) -> i32 {
    guard(|| {
        let h = unsafe { obj(device)? }.0.create_descriptor_heap(cs::DescriptorHeapDesc { resources, samplers }).check()?;
        unsafe { out(heap, CompushadyDescriptorHeap(h)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_free(heap: *mut CompushadyDescriptorHeap) {
    unsafe { free(heap) }
}

/// Add `resource` as `class` (0 = CBV, 1 = SRV, 2 = UAV); its index goes to `index`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_add(heap: *const CompushadyDescriptorHeap, class: u32, resource: *const CompushadyResource, index: *mut u32) -> i32 {
    guard(|| {
        let (h, r) = unsafe { (obj(heap)?, obj(resource)?) };
        let i = match class {
            0 => h.0.add_cbv(&r.0),
            1 => h.0.add_srv(&r.0),
            2 => h.0.add_uav(&r.0),
            _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid descriptor class {class}"))),
        }
        .check()?;
        unsafe { *index.as_mut().ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL index".into()))? = i };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_add_sampler(heap: *const CompushadyDescriptorHeap, sampler: *const CompushadySampler, index: *mut u32) -> i32 {
    guard(|| {
        let (h, s) = unsafe { (obj(heap)?, obj(sampler)?) };
        let i = h.0.add_sampler(&s.0).check()?;
        unsafe { *index.as_mut().ok_or_else(|| set_error(COMPUSHADY_ERROR_VALUE, "NULL index".into()))? = i };
        Ok(())
    })
}

/// Replace the resource at `index` (class as in `compushady_descriptor_heap_add`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_set(heap: *const CompushadyDescriptorHeap, index: u32, class: u32, resource: *const CompushadyResource) -> i32 {
    guard(|| {
        let (h, r) = unsafe { (obj(heap)?, obj(resource)?) };
        match class {
            0 => h.0.set_cbv(index, &r.0),
            1 => h.0.set_srv(index, &r.0),
            2 => h.0.set_uav(index, &r.0),
            _ => return Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid descriptor class {class}"))),
        }
        .check()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_set_sampler(heap: *const CompushadyDescriptorHeap, index: u32, sampler: *const CompushadySampler) -> i32 {
    guard(|| {
        let (h, s) = unsafe { (obj(heap)?, obj(sampler)?) };
        h.0.set_sampler(index, &s.0).check()
    })
}

/// Release resource `index` (`sampler` != 0: sampler index); reused once queued work is done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_remove(heap: *const CompushadyDescriptorHeap, index: u32, sampler: u32) -> i32 {
    guard(|| {
        let h = unsafe { obj(heap)? };
        if sampler != 0 { h.0.remove_sampler(index) } else { h.0.remove(index) }.check()
    })
}

/// Indices in use and capacities.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_descriptor_heap_info(heap: *const CompushadyDescriptorHeap, resources: *mut u32, samplers: *mut u32, resource_capacity: *mut u32, sampler_capacity: *mut u32) -> i32 {
    guard(|| {
        let h = unsafe { obj(heap)? };
        let (r, s) = h.0.len();
        let d = h.0.desc();
        unsafe {
            for (p, v) in [(resources, r as u32), (samplers, s as u32), (resource_capacity, d.resources), (sampler_capacity, d.samplers)] {
                if let Some(p) = p.as_mut() {
                    *p = v;
                }
            }
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------------
// Command lists

/// Operations recorded to be submitted at once. The handle stays valid (and must still be freed)
/// after `compushady_device_submit` and `compushady_command_list_finish`, but is empty then.
pub struct CompushadyCommandList(std::sync::Mutex<Option<cs::CommandList>>);

/// Run `f` on the recording list of `list`.
unsafe fn with_list<R>(list: *mut CompushadyCommandList, f: impl FnOnce(&mut cs::CommandList) -> Result<R, i32>) -> Result<R, i32> {
    let l = unsafe { obj(list as *const CompushadyCommandList)? };
    let mut guard = l.0.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_mut() {
        Some(list) => f(list),
        None => Err(set_error(COMPUSHADY_ERROR_VALUE, "the command list was already submitted or finished".into())),
    }
}

fn copy_region(r: Option<&CompushadyCopyRegion>) -> Result<cs::CopyRegion, i32> {
    let Some(r) = r else { return Ok(cs::CopyRegion::default()) };
    Ok(cs::CopyRegion {
        size: r.size,
        src_offset: r.src_offset,
        dst_offset: r.dst_offset,
        width: r.width,
        height: r.height,
        depth: r.depth,
        src_x: r.src_x,
        src_y: r.src_y,
        src_z: r.src_z,
        dst_x: r.dst_x,
        dst_y: r.dst_y,
        dst_z: r.dst_z,
        src_slice: r.src_slice,
        dst_slice: r.dst_slice,
        src_mip: r.src_mip,
        dst_mip: r.dst_mip,
        src_plane: plane(r.src_plane)?,
        dst_plane: plane(r.dst_plane)?,
    })
}

/// A new, empty command list; free it with `compushady_command_list_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_command_list(device: *const CompushadyDevice, list: *mut *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let l = unsafe { obj(device)? }.0.create_command_list().check()?;
        unsafe { out(list, CompushadyCommandList(std::sync::Mutex::new(Some(l)))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_free(list: *mut CompushadyCommandList) {
    unsafe { free(list) }
}

/// Record a dispatch of `x * y * z` thread groups.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch(
    list: *mut CompushadyCommandList,
    compute: *const CompushadyCompute,
    x: u32,
    y: u32,
    z: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let c = unsafe { obj(compute)? };
        unsafe { with_list(list, |l| l.dispatch(&c.0, x, y, z, bytes_arg(push, push_len)).check()) }
    })
}

/// Record an indirect dispatch (group counts, 3 x u32, read from `args` at `offset`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch_indirect(
    list: *mut CompushadyCommandList,
    compute: *const CompushadyCompute,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let (c, a) = unsafe { (obj(compute)?, obj(args)?) };
        unsafe { with_list(list, |l| l.dispatch_indirect(&c.0, &a.0, offset, bytes_arg(push, push_len)).check()) }
    })
}

/// Record `x * y * z` rays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch_rays(
    list: *mut CompushadyCommandList,
    raytracer: *const CompushadyRayTracer,
    x: u32,
    y: u32,
    z: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(raytracer)? };
        unsafe { with_list(list, |l| l.dispatch_rays(&r.0, x, y, z, bytes_arg(push, push_len)).check()) }
    })
}

/// Record rays whose width, height and depth (3 x u32) are read from `args` at `offset`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch_rays_indirect(
    list: *mut CompushadyCommandList,
    raytracer: *const CompushadyRayTracer,
    args: *const CompushadyResource,
    offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let (r, a) = unsafe { (obj(raytracer)?, obj(args)?) };
        unsafe { with_list(list, |l| l.dispatch_rays_indirect(&r.0, &a.0, offset, bytes_arg(push, push_len)).check()) }
    })
}

/// Record a draw. On D3D12 `SV_VertexID`/`SV_InstanceID` do not include
/// `first_vertex`/`first_instance` (on Vulkan, Metal and WebGPU they do).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_draw(
    list: *mut CompushadyCommandList,
    rasterizer: *const CompushadyRasterizer,
    vertices: u32,
    instances: u32,
    first_vertex: u32,
    first_instance: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        unsafe { with_list(list, |l| l.draw(&r.0, vertices, instances, first_vertex, first_instance, bytes_arg(push, push_len)).check()) }
    })
}

/// Record an indirect draw (arguments as in `compushady_rasterizer_draw_indirect`); `count` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_draw_indirect(
    list: *mut CompushadyCommandList,
    rasterizer: *const CompushadyRasterizer,
    args: *const CompushadyResource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: *const CompushadyResource,
    count_offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let a = unsafe { obj(args)? };
        let c = if count.is_null() { None } else { Some((&unsafe { obj(count)? }.0, count_offset)) };
        let indirect = cs::DrawIndirect { args: &a.0, offset, draw_count, stride, count: c };
        unsafe { with_list(list, |l| l.draw_indirect(&r.0, indirect, bytes_arg(push, push_len)).check()) }
    })
}

/// Record a mesh dispatch of `x * y * z` thread groups.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch_mesh(
    list: *mut CompushadyCommandList,
    rasterizer: *const CompushadyRasterizer,
    x: u32,
    y: u32,
    z: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        unsafe { with_list(list, |l| l.dispatch_mesh(&r.0, x, y, z, bytes_arg(push, push_len)).check()) }
    })
}

/// Record indirect mesh dispatches (arguments as in `compushady_rasterizer_dispatch_mesh_indirect`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_dispatch_mesh_indirect(
    list: *mut CompushadyCommandList,
    rasterizer: *const CompushadyRasterizer,
    args: *const CompushadyResource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: *const CompushadyResource,
    count_offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let a = unsafe { obj(args)? };
        let c = if count.is_null() { None } else { Some((&unsafe { obj(count)? }.0, count_offset)) };
        let indirect = cs::DispatchMeshIndirect { args: &a.0, offset, draw_count, stride, count: c };
        unsafe { with_list(list, |l| l.dispatch_mesh_indirect(&r.0, indirect, bytes_arg(push, push_len)).check()) }
    })
}

/// Record a clear of the render targets to `color` (4 floats; NULL: transparent black) and depth to 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_clear(list: *mut CompushadyCommandList, rasterizer: *const CompushadyRasterizer, color: *const f32) -> i32 {
    guard(|| {
        let color = if color.is_null() { [0.0; 4] } else { unsafe { *(color as *const [f32; 4]) } };
        let r = unsafe { obj(rasterizer)? };
        unsafe { with_list(list, |l| l.clear(&r.0, color).check()) }
    })
}

/// Record a resolve (`compushady_resource_resolve_to`), outside render passes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_resolve(list: *mut CompushadyCommandList, src: *const CompushadyResource, dst: *const CompushadyResource) -> i32 {
    guard(|| {
        let (s, d) = unsafe { (obj(src)?, obj(dst)?) };
        unsafe { with_list(list, |l| l.resolve(&s.0, &d.0).check()) }
    })
}

/// Record a GPU copy; `region` may be NULL (whole resource).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_copy(list: *mut CompushadyCommandList, src: *const CompushadyResource, dst: *const CompushadyResource, region: *const CompushadyCopyRegion) -> i32 {
    guard(|| {
        let (s, d) = unsafe { (obj(src)?, obj(dst)?) };
        let r = copy_region(unsafe { region.as_ref() })?;
        unsafe { with_list(list, |l| l.copy(&s.0, &d.0, &r).check()) }
    })
}

/// Build (`mode` 0) or update (1) a TLAS from `count` instances: `transforms` holds 12 floats
/// (row-major 3x4) per instance; `masks`, `hit_groups` and `flags` (COMPUSHADY_INSTANCE_*) may
/// be NULL (0xff, 0 and 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_tlas(
    list: *mut CompushadyCommandList,
    tlas: *const CompushadyTlas,
    blases: *const *const CompushadyBlas,
    transforms: *const f32,
    ids: *const u32,
    masks: *const u8,
    hit_groups: *const u32,
    flags: *const u32,
    count: usize,
    mode: u32,
) -> i32 {
    guard(|| {
        let t = unsafe { obj(tlas)? };
        let mode = build_mode(mode)?;
        let blases = unsafe { handles(blases, u32::try_from(count).map_err(|_| bad("too many instances"))?)? };
        let instances = unsafe { tlas_instances(&blases, transforms, ids, masks, hit_groups, flags)? };
        unsafe { with_list(list, |l| l.build_tlas(&t.0, &instances, mode).check()) }
    })
}

/// Build (`mode` 0) or update (1) `tlas` from what `instances` holds when the list is
/// submitted (`compushady_tlas_instances_write`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_build_tlas_from(list: *mut CompushadyCommandList, tlas: *const CompushadyTlas, instances: *const CompushadyTlasInstances, mode: u32) -> i32 {
    guard(|| {
        let (t, i) = unsafe { (obj(tlas)?, obj(instances)?) };
        let mode = build_mode(mode)?;
        unsafe { with_list(list, |l| l.build_tlas_from(&t.0, &i.0, mode).check()) }
    })
}

/// When the GPU runs it, copy `count` transforms from the buffer `src` at `offset` into
/// instances `first..first + count` of `instances`: 12 floats (48 bytes, tightly packed, the
/// row-major 3x4 of `compushady_tlas_instances_write`) each; the rest of each instance is kept.
/// Builds recorded after it, and later submissions, see the new transforms; they stay until a
/// later write. `compushady_tlas_instances_write` is refused while a submission holding it
/// runs. The data is not checked. `COMPUSHADY_ERROR_VALUE` (the list stays usable) inside a
/// render pass, for objects of another device, a source that is not a buffer or is a readback
/// buffer, an `offset` not a multiple of 4, or a range past the end of `src` or past the
/// maximum; `COMPUSHADY_ERROR_UNSUPPORTED` without ray tracing. `count` 0 records nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_write_tlas_transforms(
    list: *mut CompushadyCommandList,
    instances: *const CompushadyTlasInstances,
    src: *const CompushadyResource,
    offset: u64,
    first: u32,
    count: u32,
) -> i32 {
    guard(|| {
        let (i, s) = unsafe { (obj(instances)?, obj(src)?) };
        unsafe { with_list(list, |l| l.write_tlas_transforms(&i.0, &s.0, offset, first, count).check()) }
    })
}

/// Make the next use of each of `count` resources wait for everything recorded before it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_barrier(list: *mut CompushadyCommandList, resources: *const *const CompushadyResource, count: usize) -> i32 {
    guard(|| {
        let rs = unsafe { handles(resources, u32::try_from(count).map_err(|_| set_error(COMPUSHADY_ERROR_VALUE, "too many resources".into()))?)? };
        let rs: Vec<&cs::Resource> = rs.into_iter().map(|r| &r.0).collect();
        unsafe { with_list(list, |l| l.barrier(&rs).check()) }
    })
}

/// A resource reached through a descriptor heap or bindless slots, and how
/// (`compushady_command_list_heap_accesses`). `access`: 0 Read, 1 Write, 2 ReadWrite.
#[repr(C)]
pub struct CompushadyHeapAccess {
    pub resource: *const CompushadyResource,
    pub access: u32,
}

/// The `count` declarations at `items` (NULL with `count` 0: the explicit empty declaration).
unsafe fn heap_accesses_arg<'a>(items: *const CompushadyHeapAccess, count: usize) -> Result<Vec<(&'a cs::Resource, cs::HeapAccess)>, i32> {
    let items = unsafe { array_arg(items, u32::try_from(count).map_err(|_| value_error("too many heap accesses".into()))?, "heap accesses")? };
    items
        .iter()
        .map(|a| {
            let access = match a.access {
                0 => cs::HeapAccess::Read,
                1 => cs::HeapAccess::Write,
                2 => cs::HeapAccess::ReadWrite,
                n => return Err(value_error(format!("invalid heap access {n} (0 Read, 1 Write, 2 ReadWrite)"))),
            };
            Ok((&unsafe { obj(a.resource)? }.0, access))
        })
        .collect()
}

/// Declare what the next operation on a heap or bindless pipeline reaches through the heap or
/// its bindless slots (`CommandList::heap_accesses`): it is then tracked instead of fenced.
/// `items` may be NULL with `count` 0: the operation reaches nothing beyond its slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_heap_accesses(list: *mut CompushadyCommandList, items: *const CompushadyHeapAccess, count: usize) -> i32 {
    guard(|| {
        let uses = unsafe { heap_accesses_arg(items, count)? };
        unsafe { with_list(list, |l| l.heap_accesses(&uses).check()) }
    })
}

/// Declare what every following heap or bindless operation reaches through the heap, until
/// replaced or `compushady_command_list_clear_heap_accesses` (`CommandList::set_heap_accesses`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_heap_accesses(list: *mut CompushadyCommandList, items: *const CompushadyHeapAccess, count: usize) -> i32 {
    guard(|| {
        let uses = unsafe { heap_accesses_arg(items, count)? };
        unsafe { with_list(list, |l| l.set_heap_accesses(&uses).check()) }
    })
}

/// Drop the `compushady_command_list_set_heap_accesses` declaration.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_clear_heap_accesses(list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        unsafe {
            with_list(list, |l| {
                l.clear_heap_accesses();
                Ok(())
            })
        }
    })
}

/// The byte offsets (multiples of 256, at most 8) of the dynamic constant buffers of the
/// following operations, one per `dynamic_cbv` slot of their pipelines, until the next call
/// (`CommandList::set_dynamic_offsets`). The one-shot calls (`compushady_compute_dispatch`, ...)
/// read every dynamic slot at offset 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_dynamic_offsets(list: *mut CompushadyCommandList, offsets: *const u32, count: usize) -> i32 {
    guard(|| {
        let offsets = unsafe { array_arg(offsets, u32::try_from(count).map_err(|_| value_error("too many dynamic offsets".into()))?, "dynamic offsets")? };
        unsafe { with_list(list, |l| l.set_dynamic_offsets(offsets).check()) }
    })
}

/// A colour target of a render pass. `load`: 0 Load, 1 Clear (to `clear`), 2 DontCare;
/// `store` non-zero keeps what the pass drew.
#[repr(C)]
pub struct CompushadyColorTarget {
    pub view: *const CompushadyResource,
    pub load: u32,
    pub clear: [f32; 4],
    pub store: u32,
}

/// The depth target of a render pass (`load` and `store` as in `CompushadyColorTarget`).
/// `stencil_load` (0 Load, 1 Clear with `stencil_clear` (0..255), 2 DontCare) is the stencil
/// plane's: the stencil is always stored. A depth-only target has no stencil, and takes only
/// 2 (DontCare); set it explicitly, because a zeroed struct asks for Load, which is an error.
#[repr(C)]
pub struct CompushadyDepthTarget {
    pub view: *const CompushadyResource,
    pub load: u32,
    pub clear: f32,
    pub store: u32,
    pub stencil_load: u32,
    pub stencil_clear: u32,
}

/// `color_count` colour targets (at most 8) and an optional depth target (`depth` NULL: none).
#[repr(C)]
pub struct CompushadyRenderPassDesc {
    pub color: *const CompushadyColorTarget,
    pub color_count: u32,
    pub depth: *const CompushadyDepthTarget,
}

fn load<T>(load: u32, clear: T) -> Result<cs::Load<T>, i32> {
    match load {
        0 => Ok(cs::Load::Load),
        1 => Ok(cs::Load::Clear(clear)),
        2 => Ok(cs::Load::DontCare),
        _ => Err(value_error(format!("invalid load {load} (0 Load, 1 Clear, 2 DontCare)"))),
    }
}

/// Open a render pass: the draws until `compushady_command_list_end_render` draw into its
/// targets. Viewport and scissor start as the whole target, the blend constant as zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_begin_render(list: *mut CompushadyCommandList, desc: *const CompushadyRenderPassDesc) -> i32 {
    guard(|| {
        let desc = unsafe { obj(desc)? };
        let color = unsafe { array_arg(desc.color, desc.color_count, "color targets")? }
            .iter()
            .map(|c| Ok(cs::ColorTarget { view: &unsafe { obj(c.view)? }.0, load: load(c.load, c.clear)?, store: c.store != 0, resolve: None }))
            .collect::<Result<Vec<_>, i32>>()?;
        let depth = match unsafe { desc.depth.as_ref() } {
            None => None,
            Some(d) => Some(cs::DepthTarget {
                view: &unsafe { obj(d.view)? }.0,
                load: load(d.load, d.clear)?,
                store: d.store != 0,
                stencil: load(d.stencil_load, u8::try_from(d.stencil_clear).map_err(|_| value_error(format!("invalid stencil clear {} (0..255)", d.stencil_clear)))?)?,
                resolve: None,
            }),
        };
        unsafe { with_list(list, |l| l.begin_render(&cs::RenderPassDesc { color: &color, depth }).check()) }
    })
}

/// Close the open render pass.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_end_render(list: *mut CompushadyCommandList) -> i32 {
    guard(|| unsafe { with_list(list, |l| l.end_render().check()) })
}

/// Set the viewport of the open pass (pixels; depths in [0, 1]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_viewport(list: *mut CompushadyCommandList, x: f32, y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32) -> i32 {
    guard(|| unsafe { with_list(list, |l| l.set_viewport(cs::Viewport { x, y, width, height, min_depth, max_depth }).check()) })
}

/// Set the scissor rectangle of the open pass (pixels, within the targets).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_scissor(list: *mut CompushadyCommandList, x: u32, y: u32, width: u32, height: u32) -> i32 {
    guard(|| unsafe { with_list(list, |l| l.set_scissor(cs::Rect { x, y, width, height }).check()) })
}

/// Set the blend constant (4 floats) of the open pass.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_blend_constant(list: *mut CompushadyCommandList, color: *const f32) -> i32 {
    guard(|| {
        if color.is_null() {
            return Err(value_error("unexpected NULL blend constant".into()));
        }
        let color = unsafe { *(color as *const [f32; 4]) };
        unsafe { with_list(list, |l| l.set_blend_constant(color).check()) }
    })
}

/// Set the index buffer of the open pass: `buffer` from byte `offset`, `format` 0 = u16, 1 = u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_index_buffer(list: *mut CompushadyCommandList, buffer: *const CompushadyResource, offset: u64, format: u32) -> i32 {
    guard(|| {
        let b = unsafe { obj(buffer)? };
        let format = index_format(format)?;
        unsafe { with_list(list, |l| l.set_index_buffer(&b.0, offset, format).check()) }
    })
}

/// 1 when pipelines read vertex buffers (`CompushadyRasterizerDesc2.vertex_buffers`,
/// `Capabilities::vertex_buffers`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_vertex_buffers(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().vertex_buffers) as u32
}

/// The buffer of vertex buffer slot `slot` for the following draws of the open pass: `buffer`
/// from byte `offset` (a multiple of 4). A pass starts with none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_vertex_buffer(list: *mut CompushadyCommandList, slot: u32, buffer: *const CompushadyResource, offset: u64) -> i32 {
    guard(|| {
        let b = unsafe { obj(buffer)? };
        unsafe { with_list(list, |l| l.set_vertex_buffer(slot, &b.0, offset).check()) }
    })
}

/// Record an indexed draw in the open pass, from its index buffer. On D3D12 `SV_VertexID` does
/// not include `base_vertex` (on Vulkan, Metal and WebGPU it does).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_draw_indexed(
    list: *mut CompushadyCommandList,
    rasterizer: *const CompushadyRasterizer,
    indices: u32,
    instances: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        unsafe { with_list(list, |l| l.draw_indexed(&r.0, indices, instances, first_index, base_vertex, first_instance, bytes_arg(push, push_len)).check()) }
    })
}

/// Record indexed draws in the open pass with arguments in `args` (5 x u32 per draw: index
/// count, instance count, first index, base vertex, first instance) at `offset`, `draw_count`
/// draws `stride` (at least 20) bytes apart; `count` (may be NULL) holds the actual number of
/// draws (u32 at `count_offset`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_draw_indexed_indirect(
    list: *mut CompushadyCommandList,
    rasterizer: *const CompushadyRasterizer,
    args: *const CompushadyResource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: *const CompushadyResource,
    count_offset: u64,
    push: *const u8,
    push_len: usize,
) -> i32 {
    guard(|| {
        let r = unsafe { obj(rasterizer)? };
        let a = unsafe { obj(args)? };
        let c = if count.is_null() { None } else { Some((&unsafe { obj(count)? }.0, count_offset)) };
        let indirect = cs::DrawIndirect { args: &a.0, offset, draw_count, stride, count: c };
        unsafe { with_list(list, |l| l.draw_indexed_indirect(&r.0, indirect, bytes_arg(push, push_len)).check()) }
    })
}

/// Name the list (capture tools, device-lost reports). A NULL label is refused
/// (`COMPUSHADY_ERROR_VALUE`); there is no way to clear a label.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_set_label(list: *mut CompushadyCommandList, label: *const c_char) -> i32 {
    guard(|| {
        let label = unsafe { str_arg(label)? };
        unsafe { with_list(list, |l| Ok(l.set_label(label))) }
    })
}

/// Open a debug group; a list must close every group it opens.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_push_group(list: *mut CompushadyCommandList, name: *const c_char) -> i32 {
    guard(|| {
        let name = unsafe { str_arg(name)? };
        unsafe { with_list(list, |l| Ok(l.push_group(name))) }
    })
}

/// Close the innermost debug group.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_pop_group(list: *mut CompushadyCommandList) -> i32 {
    guard(|| unsafe { with_list(list, |l| l.pop_group().check()) })
}

/// A point marker.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_marker(list: *mut CompushadyCommandList, name: *const c_char) -> i32 {
    guard(|| {
        let name = unsafe { str_arg(name)? };
        unsafe { with_list(list, |l| Ok(l.marker(name))) }
    })
}

/// Record a timestamp in slot `index`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_write_timestamp(list: *mut CompushadyCommandList, queries: *const CompushadyTimestamps, index: u32) -> i32 {
    guard(|| {
        let q = unsafe { obj(queries)? };
        unsafe { with_list(list, |l| l.write_timestamp(&q.0, index).check()) }
    })
}

/// Write slots `start..end` as little-endian u64 ticks into `buffer` at `offset`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_resolve_timestamps(
    list: *mut CompushadyCommandList,
    queries: *const CompushadyTimestamps,
    start: u32,
    end: u32,
    buffer: *const CompushadyResource,
    offset: u64,
) -> i32 {
    guard(|| {
        let q = unsafe { obj(queries)? };
        let b = unsafe { obj(buffer)? };
        unsafe { with_list(list, |l| l.resolve_timestamps(&q.0, start..end, &b.0, offset).check()) }
    })
}

/// Submit `list` to the queue of its kind (consumed even on error: later calls on the handle
/// fail, free it as usual); `fence` receives the completion. The one-shot `*_submit` helpers
/// record main lists and return main-queue fences.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_submit(device: *const CompushadyDevice, list: *mut CompushadyCommandList, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let taken = unsafe { obj(list as *const CompushadyCommandList)? }.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(l) = taken else {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "the command list was already submitted".into()));
        };
        let f = d.0.submit(l).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

// ---------------------------------------------------------------------------------------------
// Reusable command lists

/// A list closed for reuse by `compushady_command_list_finish`: submit it with
/// `compushady_device_submit_recorded` as often as needed, also while earlier submissions run.
/// The commands keep what they had when recorded (push constants, regions, bindings); per-submit
/// data goes through the contents of buffers, textures and TLAS instances. Freeing it while
/// submissions run is safe: their fences keep it alive.
pub struct CompushadyRecordedList(cs::RecordedList);

/// 1 when the device has reusable command lists (`compushady_device_create_reusable_command_list`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_reusable_lists(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().reusable_lists) as u32
}

/// A new, empty command list that `compushady_command_list_finish` can close for reuse. It
/// records like any list, and `compushady_device_submit` can also submit it once.
/// `COMPUSHADY_ERROR_UNSUPPORTED` without `compushady_device_has_reusable_lists`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_reusable_command_list(device: *const CompushadyDevice, list: *mut *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let l = unsafe { obj(device)? }.0.create_reusable_command_list().check()?;
        unsafe { out(list, CompushadyCommandList(std::sync::Mutex::new(Some(l)))) }
    })
}

/// Close a list from `compushady_device_create_reusable_command_list` for reuse; `out` receives
/// the recorded list (free it with `compushady_recorded_list_free`). The list is consumed
/// whether it succeeds or fails, as by `compushady_device_submit`: later calls on the handle
/// fail, free it as usual. `COMPUSHADY_ERROR_VALUE` for a list from
/// `compushady_device_create_command_list`, or with a render pass or a debug group open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_command_list_finish(list: *mut CompushadyCommandList, out_recorded: *mut *mut CompushadyRecordedList) -> i32 {
    guard(|| {
        let taken = unsafe { obj(list as *const CompushadyCommandList)? }.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(l) = taken else {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "the command list was already submitted or finished".into()));
        };
        if out_recorded.is_null() {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL output pointer".into()));
        }
        let r = l.finish().check()?;
        unsafe { out(out_recorded, CompushadyRecordedList(r)) }
    })
}

/// Submit a recorded list to the queue of its kind; `fence` receives this submission's
/// completion. It may be called again before earlier submissions complete; the queue runs them in
/// order. A failure leaves the recorded list usable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_submit_recorded(device: *const CompushadyDevice, recorded: *const CompushadyRecordedList, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let (d, r) = unsafe { (obj(device)?, obj(recorded)?) };
        let f = d.0.submit_recorded(&r.0).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// The recorded list's label: the list's at finish, or the last set; free it with
/// `compushady_string_free` (NULL for a NULL list).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_recorded_list_label(recorded: *const CompushadyRecordedList) -> *mut c_char {
    unsafe { recorded.as_ref() }.map_or(ptr::null_mut(), |r| owned_string(r.0.label()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_recorded_list_free(recorded: *mut CompushadyRecordedList) {
    unsafe { free(recorded) }
}

// ---------------------------------------------------------------------------------------------
// Queues

/// `CompushadyQueueKind`: the kind of a queue and of the command lists submitted to it.
pub const COMPUSHADY_QUEUE_MAIN: u32 = 0;
pub const COMPUSHADY_QUEUE_COMPUTE: u32 = 1;
pub const COMPUSHADY_QUEUE_COPY: u32 = 2;

fn queue_kind(v: u32) -> Result<cs::QueueKind, i32> {
    match v {
        COMPUSHADY_QUEUE_MAIN => Ok(cs::QueueKind::Main),
        COMPUSHADY_QUEUE_COMPUTE => Ok(cs::QueueKind::Compute),
        COMPUSHADY_QUEUE_COPY => Ok(cs::QueueKind::Copy),
        _ => Err(set_error(COMPUSHADY_ERROR_VALUE, format!("invalid queue kind {v}"))),
    }
}

/// One of the device's queues (`compushady_device_get_queue`). It keeps the device alive. A
/// queue that can't run concurrently with the main one aliases it: the same calls and results,
/// with no overlap (`compushady_device_has_async_compute`, `compushady_device_has_copy_queue`).
pub struct CompushadyQueue(cs::Queue);

/// 1 when compute lists run concurrently with the main queue (`Capabilities::async_compute`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_async_compute(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().async_compute) as u32
}

/// 1 when copy lists run concurrently with the main queue (`Capabilities::copy_queue`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_copy_queue(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().copy_queue) as u32
}

/// 1 when copy lists can write and resolve timestamps (`Capabilities::copy_timestamps`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_copy_timestamps(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().copy_timestamps) as u32
}

/// The device's queue of `kind` (`COMPUSHADY_QUEUE_*`); free it with `compushady_queue_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_get_queue(device: *const CompushadyDevice, kind: u32, queue: *mut *mut CompushadyQueue) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let kind = queue_kind(kind)?;
        unsafe { out(queue, CompushadyQueue(d.0.queue(kind))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_free(queue: *mut CompushadyQueue) {
    unsafe { free(queue) }
}

/// The queue's kind (`COMPUSHADY_QUEUE_*`; 0 for a NULL queue).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_kind(queue: *const CompushadyQueue) -> u32 {
    unsafe { queue.as_ref() }.map_or(0, |q| q.0.kind() as u32)
}

/// Submit `list`, created for this queue's kind (`COMPUSHADY_ERROR_VALUE` otherwise). The list
/// is consumed even on error, as by `compushady_device_submit`, which does the same choosing the
/// queue from the list's kind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_submit(queue: *const CompushadyQueue, list: *mut CompushadyCommandList, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let q = unsafe { obj(queue)? };
        let taken = unsafe { obj(list as *const CompushadyCommandList)? }.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(l) = taken else {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "the command list was already submitted".into()));
        };
        let f = q.0.submit(l).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Submit a recorded list, recorded for this queue's kind (`COMPUSHADY_ERROR_VALUE` otherwise,
/// and the recorded list stays usable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_submit_recorded(queue: *const CompushadyQueue, recorded: *const CompushadyRecordedList, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let (q, r) = unsafe { (obj(queue)?, obj(recorded)?) };
        let f = q.0.submit_recorded(&r.0).check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// Make later work on this queue wait on the GPU for `fence`; the CPU does not wait. A fence of
/// another queue of the same device: later list submissions wait; never needed for what command
/// lists use, it orders work compushady can't see, such as data written through a mapped buffer. A
/// fence of another device (Vulkan on both sides, else `COMPUSHADY_ERROR_UNSUPPORTED`): later lists
/// and blocking calls wait; always needed on a `compushady_create_cross_device_buffer` before this
/// device reads what the other wrote, or writes what the other still reads or writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_wait(queue: *const CompushadyQueue, fence: *const CompushadyFence) -> i32 {
    guard(|| {
        let (q, f) = unsafe { (obj(queue)?, obj(fence)?) };
        q.0.wait(&f.0).check()
    })
}

/// Make the work submitted to this queue from now on wait on the GPU until the shared fence
/// reaches `value` (what another device or API signals). `COMPUSHADY_ERROR_VALUE` for a fence of
/// another device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_wait_shared(queue: *const CompushadyQueue, timeline: *const CompushadySharedTimeline, value: u64) -> i32 {
    guard(|| {
        let (q, t) = unsafe { (obj(queue)?, obj(timeline)?) };
        q.0.wait_shared(&t.0, value).check()
    })
}

/// Set the shared fence to `value` on the GPU once the work submitted to this queue so far is
/// done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_signal_shared(queue: *const CompushadyQueue, timeline: *const CompushadySharedTimeline, value: u64) -> i32 {
    guard(|| {
        let (q, t) = unsafe { (obj(queue)?, obj(timeline)?) };
        q.0.signal_shared(&t.0, value).check()
    })
}

/// Nanoseconds per tick of timestamps written on this queue; 0 where its lists can't write
/// timestamps (and for a NULL queue).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_timestamp_period_ns(queue: *const CompushadyQueue) -> f64 {
    unsafe { queue.as_ref() }.map_or(0.0, |q| q.0.timestamp_period_ns())
}

/// A new, empty command list for a queue of `kind` (`COMPUSHADY_QUEUE_*`). Compute lists record
/// dispatches, ray tracing, acceleration-structure builds, copies, timestamps and barriers; copy
/// lists record copies, barriers and, with `compushady_device_has_copy_timestamps`, timestamps.
/// What a kind can't record is `COMPUSHADY_ERROR_VALUE`, and the list stays usable.
/// `compushady_device_submit` submits it to the queue of its kind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_command_list_for(device: *const CompushadyDevice, kind: u32, list: *mut *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let l = d.0.create_command_list_for(queue_kind(kind)?).check()?;
        unsafe { out(list, CompushadyCommandList(std::sync::Mutex::new(Some(l)))) }
    })
}

/// `compushady_device_create_reusable_command_list` for a queue of `kind`;
/// `compushady_device_submit_recorded` submits its recorded list to the queue of its kind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_create_reusable_command_list_for(device: *const CompushadyDevice, kind: u32, list: *mut *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let d = unsafe { obj(device)? };
        let l = d.0.create_reusable_command_list_for(queue_kind(kind)?).check()?;
        unsafe { out(list, CompushadyCommandList(std::sync::Mutex::new(Some(l)))) }
    })
}

/// Block until the work submitted so far on every queue is done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_wait_idle(device: *const CompushadyDevice) -> i32 {
    guard(|| unsafe { obj(device)? }.0.wait_idle().check())
}

// ---------------------------------------------------------------------------------------------
// Labels

macro_rules! set_label_fn {
    ($name:ident, $ty:ty) => {
        /// Name the object for capture tools and validation messages. A NULL label is refused
        /// (`COMPUSHADY_ERROR_VALUE`); there is no way to clear a label.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(object: *const $ty, label: *const c_char) -> i32 {
            guard(|| {
                let o = unsafe { obj(object)? };
                o.0.set_label(unsafe { str_arg(label)? });
                Ok(())
            })
        }
    };
}

set_label_fn!(compushady_resource_set_label, CompushadyResource);
set_label_fn!(compushady_compute_set_label, CompushadyCompute);
set_label_fn!(compushady_rasterizer_set_label, CompushadyRasterizer);
set_label_fn!(compushady_raytracer_set_label, CompushadyRayTracer);
set_label_fn!(compushady_sampler_set_label, CompushadySampler);
set_label_fn!(compushady_heap_set_label, CompushadyHeap);
set_label_fn!(compushady_descriptor_heap_set_label, CompushadyDescriptorHeap);
set_label_fn!(compushady_blas_set_label, CompushadyBlas);
set_label_fn!(compushady_recorded_list_set_label, CompushadyRecordedList);
set_label_fn!(compushady_queue_set_label, CompushadyQueue);
set_label_fn!(compushady_timestamps_set_label, CompushadyTimestamps);
set_label_fn!(compushady_queries_set_label, CompushadyQueries);

/// What `compushady_resource_set_label` stored; NULL for none (free with `compushady_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_label(resource: *const CompushadyResource) -> *mut c_char {
    unsafe { resource.as_ref() }.and_then(|r| r.0.label()).map_or(ptr::null_mut(), owned_string)
}

/// What `compushady_queue_set_label` stored; NULL for none (free with `compushady_string_free`).
/// A queue that aliases the main one shares its label.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_queue_label(queue: *const CompushadyQueue) -> *mut c_char {
    unsafe { queue.as_ref() }.and_then(|q| q.0.label()).map_or(ptr::null_mut(), owned_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BROKEN_WGSL: &CStr = c"@compute @workgroup_size(1)\nfn main() {\n    let x = ;\n}\n";

    const REFLECTED_WGSL: &CStr = c"struct Push { scale: u32, tint: vec4<f32> }\nvar<immediate> push: Push;\n@group(0) @binding(0) var<storage, read_write> output: array<u32>;\n@compute @workgroup_size(8, 4, 2) fn main() { output[0] = push.scale + u32(push.tint.x); }\n";

    #[test]
    fn shader_reflection_text() {
        let take = |ptr: *mut c_char| {
            let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
            unsafe { compushady_string_free(ptr) };
            text
        };
        let mut text = ptr::null_mut();
        assert_eq!(unsafe { compushady_shader_reflection_wgsl(REFLECTED_WGSL.as_ptr(), c"main".as_ptr(), &mut text) }, COMPUSHADY_OK);
        assert_eq!(
            take(text),
            "stage compute\nentry main\nthreads 8 4 2\nresource uav 0 1 output\npush 32 push\nmember 0 4 uint uint 4 1 1 0 scale\nmember 16 16 float4 float 4 4 1 0 tint\n"
        );
        // The SPIR-V of the same shader, through the handle and through its bytes: no names.
        let mut shader = ptr::null_mut();
        assert_eq!(unsafe { compushady_compile_wgsl(REFLECTED_WGSL.as_ptr(), c"main".as_ptr(), 1, &mut shader) }, COMPUSHADY_OK);
        let mut from_handle = ptr::null_mut();
        assert_eq!(unsafe { compushady_shader_reflection(shader, &mut from_handle) }, COMPUSHADY_OK);
        let from_handle = take(from_handle);
        assert!(from_handle.starts_with("stage compute\nentry main\nthreads 8 4 2\nresource uav 0 1 u0\npush 32 "), "{from_handle}");
        let (mut code, mut len) = (ptr::null(), 0);
        assert_eq!(unsafe { compushady_shader_info(shader, &mut code, &mut len, ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) }, COMPUSHADY_OK);
        let mut from_bytes = ptr::null_mut();
        assert_eq!(unsafe { compushady_shader_reflection_blob(code, len, 1, ptr::null(), &mut from_bytes) }, COMPUSHADY_OK);
        assert_eq!(take(from_bytes), from_handle);
        // MSL is not reflected, and NULL outputs are refused.
        let mut none = ptr::null_mut();
        assert_eq!(unsafe { compushady_shader_reflection_blob(code, len, 3, ptr::null(), &mut none) }, COMPUSHADY_ERROR_UNSUPPORTED);
        assert!(none.is_null());
        assert_eq!(unsafe { compushady_shader_reflection(shader, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_shader_free(shader) };
    }

    #[test]
    fn shader_cache_functions() {
        let take = |p: *mut c_char| {
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
            unsafe { compushady_string_free(p) };
            s
        };
        let dir = std::env::temp_dir().join(format!("compushady-capi-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { compushady_shader_cache_set_dir(c_dir.as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(take(compushady_shader_cache_dir()), dir.to_string_lossy());
        let stats = || {
            let mut stats = CompushadyShaderCacheStats::default();
            assert_eq!(unsafe { compushady_shader_cache_stats(&mut stats) }, COMPUSHADY_OK);
            stats
        };
        // A source of this test's own: the other tests may compile while the cache is on.
        let source = c"@group(0) @binding(0) var<storage, read_write> cached: array<u32>;\n@compute @workgroup_size(1) fn main() { cached[0] = 41u; }\n";
        let compile = || {
            let before = stats();
            let mut shader = ptr::null_mut();
            assert_eq!(unsafe { compushady_compile_wgsl(source.as_ptr(), c"main".as_ptr(), 1, &mut shader) }, COMPUSHADY_OK);
            let (mut code, mut len) = (ptr::null(), 0);
            assert_eq!(unsafe { compushady_shader_info(shader, &mut code, &mut len, ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) }, COMPUSHADY_OK);
            let bytes = unsafe { slice::from_raw_parts(code, len) }.to_vec();
            unsafe { compushady_shader_free(shader) };
            (bytes, before)
        };
        let (first, before) = compile();
        assert!(stats().misses > before.misses);
        assert!(stats().entries >= 1 && stats().bytes > first.len() as u64);
        let (second, before) = compile();
        assert!(stats().hits > before.hits);
        assert_eq!(first, second);
        // The cap, and clearing.
        assert_eq!(compushady_shader_cache_set_max_size(1 << 20), COMPUSHADY_OK);
        assert_eq!(compushady_shader_cache_max_size(), 1 << 20);
        assert_eq!(compushady_shader_cache_clear(), COMPUSHADY_OK);
        let (third, before) = compile();
        assert!(stats().misses > before.misses);
        assert_eq!(first, third);
        // Off: no directory, and NULL arguments are refused.
        assert_eq!(compushady_shader_cache_set_enabled(0), COMPUSHADY_OK);
        assert!(compushady_shader_cache_dir().is_null());
        assert_eq!((stats().entries, stats().bytes), (0, 0));
        assert_eq!(unsafe { compushady_shader_cache_set_dir(ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_shader_cache_stats(ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shader_errors_carry_diagnostics() {
        let mut shader = ptr::null_mut();
        let code = unsafe { compushady_compile_wgsl(BROKEN_WGSL.as_ptr(), c"main".as_ptr(), 1, &mut shader) };
        assert_eq!(code, COMPUSHADY_ERROR_SHADER);
        assert!(!unsafe { CStr::from_ptr(compushady_last_error()) }.to_bytes().is_empty());
        assert!(compushady_last_diagnostic_count() >= 1);
        let mut d = CompushadyDiagnostic { file: ptr::null(), line: 0, column: 0, severity: 99, message: ptr::null() };
        assert_eq!(unsafe { compushady_last_diagnostic(0, &mut d) }, COMPUSHADY_OK);
        assert_eq!((d.line, d.column, d.severity), (3, 13, COMPUSHADY_SEVERITY_ERROR));
        assert_eq!(unsafe { CStr::from_ptr(d.file) }, c"<source>");
        assert!(!unsafe { CStr::from_ptr(d.message) }.to_bytes().is_empty());
        assert_eq!(unsafe { compushady_last_diagnostic(999, &mut d) }, COMPUSHADY_ERROR_VALUE);
        // A failure that isn't a shader's clears them.
        let code = unsafe { compushady_compile_wgsl(BROKEN_WGSL.as_ptr(), c"main".as_ptr(), 99, &mut shader) };
        assert_eq!(code, COMPUSHADY_ERROR_VALUE);
        assert_eq!(compushady_last_diagnostic_count(), 0);
    }

    unsafe extern "C" fn callback(path: *const c_char, _user: *mut c_void) -> *const c_char {
        if unsafe { CStr::from_ptr(path) } == c"cb.hlsl" { c"uint C() { return 4; }".as_ptr() } else { ptr::null() }
    }

    #[test]
    fn options_struct() {
        let defines = [CompushadyDefine { name: c"A".as_ptr(), value: c"1".as_ptr() }, CompushadyDefine { name: c"B".as_ptr(), value: ptr::null() }];
        let files = [CompushadyIncludeFile { path: c"./lib\\a.hlsl".as_ptr(), text: c"uint A() { return 2; }".as_ptr() }];
        let mut c = CompushadyCompileOptions::zeroed();
        c.defines = defines.as_ptr();
        c.defines_count = 2;
        c.include_files = files.as_ptr();
        c.include_files_count = 1;
        c.include_callback = Some(callback);
        c.name = c"main.hlsl".as_ptr();
        c.hlsl_version = 2018;
        c.enable_16bit_types = 1;
        c.optimization = 2;
        c.debug_info = 1;
        c.warnings_as_errors = 1;
        c.row_major = 1;
        c.spirv_env = 3;
        let o = unsafe { compile_options(&c) }.unwrap();
        assert_eq!(o.defines, vec![("A".to_string(), "1".to_string()), ("B".to_string(), String::new())]);
        let r = o.includes.as_ref().unwrap();
        assert_eq!(r.resolve("lib/a.hlsl").as_deref(), Some("uint A() { return 2; }"));
        assert_eq!(r.resolve("cb.hlsl").as_deref(), Some("uint C() { return 4; }"));
        assert_eq!(r.resolve("nope.hlsl"), None);
        assert_eq!(o.name.as_deref(), Some("main.hlsl"));
        assert_eq!((o.hlsl_version, o.optimization, o.spirv_env), (2018, cs::shaders::Optimization::O1, Some(cs::shaders::SpirvEnv::Vulkan1_3)));
        assert!(o.enable_16bit_types && o.debug_info && o.warnings_as_errors && o.row_major);

        let z = unsafe { compile_options(&CompushadyCompileOptions::zeroed()) }.unwrap();
        assert!(z.defines.is_empty() && z.includes.is_none() && z.name.is_none() && z.hlsl_version == 0);
        assert!(z.optimization == cs::shaders::Optimization::O3 && z.spirv_env.is_none() && !z.debug_info);

        c.optimization = 9;
        assert_eq!(unsafe { compile_options(&c) }.err(), Some(COMPUSHADY_ERROR_VALUE));
    }

    /// What the include callback was asked and what was freed, through `include_user`.
    #[derive(Default)]
    struct Calls {
        asked: Vec<String>,
        freed: Vec<String>,
    }

    unsafe extern "C" fn counting_callback(path: *const c_char, user: *mut c_void) -> *const c_char {
        let calls = unsafe { &mut *(user as *mut Calls) };
        let path = unsafe { CStr::from_ptr(path) }.to_str().unwrap().to_string();
        calls.asked.push(path.clone());
        let text: &CStr = match path.as_str() {
            "both.hlsl" => c"from the callback",
            "callback.hlsl" => c"from the callback",
            "latin1.hlsl" => c"// caf\xe9",
            _ => return ptr::null(),
        };
        // A copy the free callback releases, so a double free or a free of NULL would show.
        CString::from(text).into_raw()
    }

    unsafe extern "C" fn counting_free(text: *const c_char, user: *mut c_void) {
        let calls = unsafe { &mut *(user as *mut Calls) };
        assert!(!text.is_null());
        let text = unsafe { CString::from_raw(text as *mut c_char) };
        calls.freed.push(text.to_string_lossy().into_owned());
    }

    /// Files, then the callback, then the directories; every non-NULL text is freed once with
    /// the user pointer, NULL never is.
    #[test]
    fn include_lookup_order_and_free() {
        let dir = std::env::temp_dir().join(format!("compushady-capi-includes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["both.hlsl", "dir.hlsl", "file.hlsl"] {
            std::fs::write(dir.join(name), "from the directory").unwrap();
        }
        let files = [CompushadyIncludeFile { path: c"file.hlsl".as_ptr(), text: c"from the files".as_ptr() }];
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();
        let dirs = [dir_c.as_ptr()];
        let mut calls = Calls::default();
        let mut c = CompushadyCompileOptions::zeroed();
        c.include_files = files.as_ptr();
        c.include_files_count = 1;
        c.include_callback = Some(counting_callback);
        c.include_free = Some(counting_free);
        c.include_user = &mut calls as *mut Calls as *mut c_void;
        c.include_dirs = dirs.as_ptr();
        c.include_dirs_count = 1;
        let o = unsafe { compile_options(&c) }.unwrap();
        let r = o.includes.as_ref().unwrap();
        assert_eq!(r.resolve("file.hlsl").as_deref(), Some("from the files"));
        assert_eq!(r.resolve("both.hlsl").as_deref(), Some("from the callback"));
        assert_eq!(r.resolve("callback.hlsl").as_deref(), Some("from the callback"));
        assert_eq!(r.resolve("dir.hlsl").as_deref(), Some("from the directory"));
        assert_eq!(r.resolve("nowhere.hlsl"), None);
        // Not converted lossily: refused with a message at the include.
        assert_eq!(r.resolve("latin1.hlsl").as_deref(), Some("#error \"latin1.hlsl is not valid UTF-8 (include callback)\"\n"));
        drop(o);
        // The files answered first, so the callback never saw file.hlsl.
        assert_eq!(calls.asked, ["both.hlsl", "callback.hlsl", "dir.hlsl", "nowhere.hlsl", "latin1.hlsl"]);
        assert_eq!(calls.freed, ["from the callback", "from the callback", "// caf\u{fffd}"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn first_device() -> *mut CompushadyDevice {
        let name = compushady_default_backend();
        let backend = unsafe { CStr::from_ptr(name) }.to_owned();
        unsafe { compushady_string_free(name) };
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_list_create(backend.as_ptr(), 0, &mut list) }, COMPUSHADY_OK);
        let mut device = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_list_get(list, 0, &mut device) }, COMPUSHADY_OK);
        unsafe { compushady_device_list_free(list) };
        device
    }

    #[test]
    fn groups_labels_and_a_lost_device() {
        let device = first_device();
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_set_label(list, c"frame".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_push_group(list, c"shadows".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_marker(list, c"cascade 0".as_ptr()) }, COMPUSHADY_OK);
        // NULL arguments are refused, not crashed on.
        assert_eq!(unsafe { compushady_command_list_set_label(list, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_command_list_push_group(ptr::null_mut(), c"x".as_ptr()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_command_list_marker(list, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_device_create_timestamps(device, 1, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        let mut fence = ptr::null_mut();
        // Unbalanced: refused at submit.
        assert_eq!(unsafe { compushady_device_submit(device, list, &mut fence) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_command_list_free(list) };
        // A balanced group submits; a pop with nothing open is refused.
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_pop_group(list) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_command_list_push_group(list, c"g".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_pop_group(list) }, COMPUSHADY_OK);
        let mut fence = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_submit(device, list, &mut fence) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_fence_wait(fence) }, COMPUSHADY_OK);
        unsafe {
            compushady_fence_free(fence);
            compushady_command_list_free(list);
        }
        assert_eq!(unsafe { compushady_device_debug_lose(device, c"test hook".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_device_is_lost(device) }, 1);
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_ERROR_DEVICE_LOST);
        let mut report: CompushadyDeviceLostReport = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { compushady_last_device_lost_report(&mut report) }, COMPUSHADY_OK);
        assert_eq!(unsafe { CStr::from_ptr(report.reason) }.to_str().unwrap(), "test hook");
        if std::env::var_os("COMPUSHADY_BREADCRUMBS").is_none() {
            assert_eq!(report.has_report, 0);
        }
        // Any other failure clears it.
        assert_eq!(unsafe { compushady_device_debug_lose(device, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_last_device_lost_report(&mut report) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_device_free(device) };
    }

    #[test]
    fn timestamps_resolve_into_a_readback_buffer() {
        let device = first_device();
        if unsafe { compushady_device_has_timestamps(device) } == 0 {
            let mut ts = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_timestamps(device, 2, &mut ts) }, COMPUSHADY_ERROR_UNSUPPORTED);
            println!("skipped: no timestamps");
            unsafe { compushady_device_free(device) };
            return;
        }
        assert!(unsafe { compushady_device_timestamp_period_ns(device) } > 0.0);
        let mut ts = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_timestamps(device, 2, &mut ts) }, COMPUSHADY_OK);
        let mut rb = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_buffer(device, 2, 16, 0, 0, ptr::null(), 0, 0, &mut rb) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_resource_set_label(rb, c"ticks".as_ptr()) }, COMPUSHADY_OK);
        let label = unsafe { compushady_resource_label(rb) };
        assert_eq!(unsafe { CStr::from_ptr(label) }, c"ticks");
        unsafe { compushady_string_free(label) };
        assert_eq!(unsafe { compushady_timestamps_set_label(ts, c"frame timings".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_timestamps_set_label(ts, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        let mut queue = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_get_queue(device, 0, &mut queue) }, COMPUSHADY_OK);
        assert!(unsafe { compushady_queue_label(queue) }.is_null());
        assert_eq!(unsafe { compushady_queue_set_label(queue, c"main queue".as_ptr()) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_queue_set_label(queue, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        let label = unsafe { compushady_queue_label(queue) };
        assert_eq!(unsafe { CStr::from_ptr(label) }, c"main queue");
        unsafe { compushady_string_free(label) };
        assert!(unsafe { compushady_queue_label(ptr::null()) }.is_null());
        unsafe { compushady_queue_free(queue) };
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_write_timestamp(list, ts, 0) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_write_timestamp(list, ts, 1) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_resolve_timestamps(list, ts, 0, 2, rb, 0) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_command_list_resolve_timestamps(list, ts, 0, 3, rb, 0) }, COMPUSHADY_ERROR_VALUE);
        let mut fence = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_submit(device, list, &mut fence) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_fence_wait(fence) }, COMPUSHADY_OK);
        let mut out = [0u8; 16];
        let mut written = 0usize;
        assert_eq!(unsafe { compushady_resource_readback(rb, 0, 0, out.as_mut_ptr(), 16, &mut written) }, COMPUSHADY_OK);
        let (a, b) = (u64::from_le_bytes(out[..8].try_into().unwrap()), u64::from_le_bytes(out[8..].try_into().unwrap()));
        assert!(a != 0 && a <= b, "{a} {b}");
        unsafe {
            compushady_fence_free(fence);
            compushady_command_list_free(list);
            compushady_resource_free(rb);
            compushady_timestamps_free(ts);
            compushady_device_free(device);
        }
    }

    #[test]
    fn int64_atomics_match_rust() {
        let device = first_device();
        let caps = unsafe { &*device }.0.capabilities();
        assert_eq!(unsafe { compushady_device_has_int64_atomics(device) }, caps.int64_atomics as u32);
        assert_eq!(unsafe { compushady_device_has_int64_atomics_shared(device) }, caps.int64_atomics_shared as u32);
        assert_eq!(unsafe { compushady_device_has_int64_atomics(ptr::null()) }, 0);
        assert_eq!(unsafe { compushady_device_has_int64_atomics_shared(ptr::null()) }, 0);
        assert_eq!(unsafe { compushady_device_has_int64_atomics_min_max(device) }, caps.int64_atomics_min_max as u32);
        assert_eq!(unsafe { compushady_device_has_int64_atomics_min_max(ptr::null()) }, 0);
        unsafe { compushady_device_free(device) };
    }

    #[test]
    fn cross_device_buffer_refuses_null() {
        let mut buffers = [ptr::null_mut(); 2];
        let devices: [*const CompushadyDevice; 2] = [ptr::null(); 2];
        let create = |devices, buffers| unsafe { compushady_create_cross_device_buffer(devices, 2, 256, 0, 0, buffers) };
        assert_eq!(create(ptr::null(), buffers.as_mut_ptr()), COMPUSHADY_ERROR_VALUE);
        assert_eq!(create(devices.as_ptr(), ptr::null_mut()), COMPUSHADY_ERROR_VALUE);
        assert_eq!(create(devices.as_ptr(), buffers.as_mut_ptr()), COMPUSHADY_ERROR_VALUE);
        assert!(buffers.iter().all(|b| b.is_null()));
        assert_eq!(unsafe { compushady_device_has_cross_device_buffers(ptr::null()) }, 0);
    }

    #[test]
    fn cross_device_buffer_needs_two_devices() {
        let device = first_device();
        let has = unsafe { compushady_device_has_cross_device_buffers(device) };
        assert_eq!(has, unsafe { &*device }.0.capabilities().cross_device_buffers as u32);
        let devices = [device.cast_const()];
        let mut buffer = ptr::null_mut();
        assert_eq!(unsafe { compushady_create_cross_device_buffer(devices.as_ptr(), 1, 256, 0, 0, &mut buffer) }, COMPUSHADY_ERROR_VALUE);
        assert!(buffer.is_null());
        unsafe { compushady_device_free(device) };
    }

    #[test]
    fn shared_fences_round_trip() {
        let device = first_device();
        let has = unsafe { compushady_device_has_shared_fences(device) };
        assert_eq!(has, unsafe { &*device }.0.capabilities().shared_fences as u32);
        let mut t = ptr::null_mut();
        let r = unsafe { compushady_device_create_shared_fence(device, 2, &mut t) };
        if has == 0 {
            assert_eq!(r, COMPUSHADY_ERROR_UNSUPPORTED);
            unsafe { compushady_device_free(device) };
            return;
        }
        assert_eq!(r, 0);
        let mut v = 0;
        assert_eq!(unsafe { compushady_shared_timeline_value(t, &mut v) }, 0);
        assert_eq!(v, 2);
        assert_eq!(unsafe { compushady_shared_timeline_signal(t, 4) }, 0);
        let mut reached = 9;
        assert_eq!(unsafe { compushady_shared_timeline_wait(t, 5, 1_000_000, &mut reached) }, 0);
        assert_eq!(reached, 0);
        let mut shared = cs::SharedFence::default();
        assert_eq!(unsafe { compushady_shared_timeline_export(t, &mut shared) }, 0);
        let mut imported = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_import_fence(device, &shared, &mut imported) }, 0, "{shared:?}");
        if shared.handle_type != cs::SHARED_FENCE_OPAQUE_FD {
            assert_eq!(unsafe { compushady_shared_fence_close(&shared) }, 0);
        }
        let queue = CompushadyQueue(unsafe { &*device }.0.queue(cs::QueueKind::Main));
        assert_eq!(unsafe { compushady_queue_signal_shared(&queue, imported, 6) }, 0);
        assert_eq!(unsafe { compushady_shared_timeline_wait(t, 6, u64::MAX, &mut reached) }, 0);
        assert_eq!(reached, 1);
        assert_eq!(unsafe { compushady_queue_wait_shared(&queue, imported, 6) }, 0);
        unsafe { (&*device).0.wait_idle() }.unwrap();
        unsafe { compushady_shared_timeline_free(imported) };
        unsafe { compushady_shared_timeline_free(t) };
        drop(queue);
        unsafe { compushady_device_free(device) };
    }

    #[test]
    fn a_report_reaches_the_c_struct() {
        let report = cs::DeviceLostReport {
            list: "frame".into(),
            open_groups: vec!["shadows".into(), "cascade".into()],
            last_completed: None,
            fault_address: Some(0x1234),
            fault_resources: vec!["albedo".into()],
            details: "ring reset".into(),
            submission: 3,
            queue: cs::QueueKind::Compute,
            candidates: Vec::new(),
        };
        assert_eq!(fail(cs::Error::DeviceLost { reason: "hang".into(), report: Some(Box::new(report)) }), COMPUSHADY_ERROR_DEVICE_LOST);
        let mut r: CompushadyDeviceLostReport = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { compushady_last_device_lost_report(&mut r) }, COMPUSHADY_OK);
        let text = |p: *const c_char| unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string();
        assert_eq!((text(r.reason), r.has_report, text(r.list), text(r.details)), ("hang".into(), 1, "frame".into(), "ring reset".into()));
        assert_eq!(r.open_group_count, 2);
        let groups = unsafe { slice::from_raw_parts(r.open_groups, 2) };
        assert_eq!((text(groups[0]), text(groups[1])), ("shadows".into(), "cascade".into()));
        assert!(r.last_completed.is_null());
        assert_eq!((r.has_fault_address, r.fault_address, r.fault_resource_count), (1, 0x1234, 1));
        assert_eq!(text(unsafe { *r.fault_resources }), "albedo");
        assert_eq!((r.submission, r.queue), (3, 1));
        // Empty lists are NULL, not dangling.
        let empty = cs::DeviceLostReport { list: "l".into(), ..Default::default() };
        fail(cs::Error::DeviceLost { reason: "hang".into(), report: Some(Box::new(empty)) });
        assert_eq!(unsafe { compushady_last_device_lost_report(&mut r) }, COMPUSHADY_OK);
        assert!(r.open_groups.is_null() && r.fault_resources.is_null());
        // A later failure replaces it.
        fail(cs::Error::Value("x".into()));
        assert_eq!(unsafe { compushady_last_device_lost_report(&mut r) }, COMPUSHADY_ERROR_VALUE);
    }

    /// `data[0] += 1`.
    const COUNT: &str = r#"
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { data[0] += 1; }
"#;

    /// `dst[i] = src[i] * 2` for 64 elements.
    const DOUBLE: &str = r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2; }
"#;

    /// The backends to test (`COMPUSHADY_TEST_BACKEND` picks one), when DXC can compile the
    /// tests' shaders.
    fn test_backends() -> Vec<BackendKind> {
        if !cs::shaders::dxc::available() {
            println!("skipped: no dxc");
            return Vec::new();
        }
        let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
        BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).collect()
    }

    /// A device of each tested backend with reusable lists, as a C handle; says why others are
    /// skipped.
    fn reusable_devices() -> Vec<CompushadyDevice> {
        let mut devices = Vec::new();
        for backend in test_backends() {
            let Ok(device) = cs::Device::best(backend) else { continue };
            let d = CompushadyDevice(device);
            if unsafe { compushady_device_has_reusable_lists(&d) } == 0 {
                let mut list = ptr::null_mut();
                assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_ERROR_UNSUPPORTED);
                println!("skipped: {} has no reusable command lists", backend.name());
                continue;
            }
            devices.push(d);
        }
        devices
    }

    /// A GPU buffer holding `values` (stride 4).
    fn gpu_words(device: &cs::Device, values: &[u32]) -> cs::Buffer {
        gpu_words_with(device, values, 4)
    }

    fn gpu_words_with(device: &cs::Device, values: &[u32], stride: u32) -> cs::Buffer {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let staging = device.create_buffer(cs::BufferDesc { size: bytes.len() as u64, heap_type: cs::HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&bytes, 0).unwrap();
        let b = device.create_buffer(cs::BufferDesc { size: bytes.len() as u64, stride, ..Default::default() }).unwrap();
        staging.copy_to(&b, &cs::CopyRegion::default()).unwrap();
        b
    }

    fn read_words(device: &cs::Device, b: &cs::Buffer) -> Vec<u32> {
        let rb = device.create_buffer(cs::BufferDesc { size: b.size(), heap_type: cs::HeapType::Readback, ..Default::default() }).unwrap();
        b.copy_to(&rb, &cs::CopyRegion::default()).unwrap();
        rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// A compute pipeline of `source` with `srv` and `uav`, as a C handle.
    fn c_compute(device: &cs::Device, source: &str, srv: &[&cs::Buffer], uav: &[&cs::Buffer]) -> CompushadyCompute {
        CompushadyCompute(device.create_compute(&cs::shaders::hlsl(source, "main", "cs_6_0"), cs::ComputeDesc { srv, uav, ..Default::default() }).unwrap())
    }

    /// Close `list` for reuse; the handle is freed.
    fn c_finish(list: *mut CompushadyCommandList) -> *mut CompushadyRecordedList {
        let mut recorded = ptr::null_mut();
        assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_OK);
        unsafe { compushady_command_list_free(list) };
        recorded
    }

    fn c_submit_recorded(device: &CompushadyDevice, recorded: *const CompushadyRecordedList) -> *mut CompushadyFence {
        let mut fence = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_submit_recorded(device, recorded, &mut fence) }, COMPUSHADY_OK);
        fence
    }

    fn c_wait(fence: *mut CompushadyFence) {
        assert_eq!(unsafe { compushady_fence_wait(fence) }, COMPUSHADY_OK);
        unsafe { compushady_fence_free(fence) };
    }

    /// Spec 2026-12-02 §8 tests 1 and 8 in C: a recorded counter submitted 3 times without
    /// waiting counts 3; the label survives finish and can be changed; a recorded list freed
    /// while its submission runs completes; the list handle is empty after finish.
    #[test]
    fn recorded_list_counts_each_submit_from_c() {
        for d in reusable_devices() {
            let device = &d.0;
            let data = gpu_words(device, &[0]);
            let c = c_compute(device, COUNT, &[], &[&data]);
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_set_label(list, c"frame".as_ptr()) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let mut recorded = ptr::null_mut();
            assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_OK);
            // Consumed: later calls on the handle are refused.
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE);
            unsafe { compushady_command_list_free(list) };
            let label = |r: *const CompushadyRecordedList| {
                let s = unsafe { compushady_recorded_list_label(r) };
                let text = unsafe { CStr::from_ptr(s) }.to_str().unwrap().to_string();
                unsafe { compushady_string_free(s) };
                text
            };
            assert_eq!(label(recorded), "frame");
            assert_eq!(unsafe { compushady_recorded_list_set_label(recorded, c"tick".as_ptr()) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_recorded_list_set_label(recorded, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(label(recorded), "tick");
            let fences: Vec<_> = (0..3).map(|_| c_submit_recorded(&d, recorded)).collect();
            fences.into_iter().for_each(c_wait);
            assert_eq!(read_words(device, &data), [3], "{:?}", device.backend());
            let fence = c_submit_recorded(&d, recorded);
            unsafe { compushady_recorded_list_free(recorded) };
            c_wait(fence);
            assert_eq!(read_words(device, &data), [4], "{:?}", device.backend());
        }
    }

    /// Spec §8 test 2 in C: an upload copied and doubled; each submit reads the upload of its
    /// time.
    #[test]
    fn upload_between_recorded_submits_from_c() {
        for d in reusable_devices() {
            let device = &d.0;
            let upload = CompushadyResource(device.create_buffer(cs::BufferDesc { size: 256, heap_type: cs::HeapType::Upload, ..Default::default() }).unwrap());
            let src = CompushadyResource(gpu_words(device, &[0; 64]));
            let dst = gpu_words(device, &[0; 64]);
            let c = c_compute(device, DOUBLE, &[&src.0], &[&dst]);
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_copy(list, &upload, &src, ptr::null()) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let recorded = c_finish(list);
            for k in 1..=3u32 {
                let values: Vec<u32> = (0..64).map(|i| k * 100 + i).collect();
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                assert_eq!(unsafe { compushady_resource_upload(&upload, bytes.as_ptr(), bytes.len(), 0) }, COMPUSHADY_OK);
                c_wait(c_submit_recorded(&d, recorded));
                let expected: Vec<u32> = values.iter().map(|v| v * 2).collect();
                assert_eq!(read_words(device, &dst), expected, "{:?}: submit {k}", device.backend());
            }
            unsafe { compushady_recorded_list_free(recorded) };
        }
    }

    /// Spec §8 test 4 in C: a rebind after finish does not reach the recorded list.
    #[test]
    fn rebinding_does_not_reach_a_recorded_list_from_c() {
        for d in reusable_devices() {
            let device = &d.0;
            let a = gpu_words(device, &[0]);
            let b = CompushadyResource(gpu_words(device, &[0]));
            let c = c_compute(device, COUNT, &[], &[&a]);
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let recorded = c_finish(list);
            assert_eq!(unsafe { compushady_compute_bind(&c, 2, 0, &b) }, COMPUSHADY_OK);
            c_wait(c_submit_recorded(&d, recorded));
            assert_eq!((read_words(device, &a), read_words(device, &b.0)), (vec![1], vec![0]), "{:?}", device.backend());
            unsafe { compushady_recorded_list_free(recorded) };
        }
    }

    /// Spec §8 test 9 in C: finish of a plain list or with a group open is
    /// COMPUSHADY_ERROR_VALUE and consumes the list; a reusable list submits once; a lost device
    /// refuses a recorded submit.
    #[test]
    fn recorded_list_errors_from_c() {
        for d in reusable_devices() {
            let device = &d.0;
            let data = gpu_words(device, &[0]);
            let c = c_compute(device, COUNT, &[], &[&data]);
            let mut recorded = ptr::null_mut();
            // A plain list.
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_ERROR_VALUE);
            assert!(recorded.is_null());
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_ERROR_VALUE);
            unsafe { compushady_command_list_free(list) };
            // A group left open.
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_push_group(list, c"open".as_ptr()) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_pop_group(list) }, COMPUSHADY_ERROR_VALUE);
            unsafe { compushady_command_list_free(list) };
            // A NULL output: refused, and the list is consumed all the same.
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_finish(list, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_ERROR_VALUE);
            unsafe { compushady_command_list_free(list) };
            // A reusable list submitted once, like any list; then it cannot be finished.
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let mut fence = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_submit(&d, list, &mut fence) }, COMPUSHADY_OK);
            c_wait(fence);
            assert_eq!(unsafe { compushady_command_list_finish(list, &mut recorded) }, COMPUSHADY_ERROR_VALUE);
            unsafe { compushady_command_list_free(list) };
            assert_eq!(read_words(device, &data), [1], "{:?}", device.backend());
            // NULL objects.
            let mut fence = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_submit_recorded(&d, ptr::null(), &mut fence) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_device_has_reusable_lists(ptr::null()) }, 0);
            assert!(unsafe { compushady_recorded_list_label(ptr::null()) }.is_null());
            // A lost device.
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let recorded = c_finish(list);
            assert_eq!(unsafe { compushady_device_debug_lose(&d, c"test hook".as_ptr()) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_device_submit_recorded(&d, recorded, &mut fence) }, COMPUSHADY_ERROR_DEVICE_LOST);
            unsafe { compushady_recorded_list_free(recorded) };
        }
    }

    /// A ray from the origin along +x: `result` gets the hit distance and the instance id, or -1.
    const RAY_X: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(1, 0, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    result[0] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
    result[1] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? (float)q.CommittedInstanceID() : -1;
}
"#;

    /// The 36 vertices (12 triangles) of the box [-0.5, 0.5]^3, as u32 bits.
    fn unit_box() -> Vec<u32> {
        let mut v = Vec::new();
        for axis in 0..3 {
            for side in [-0.5f32, 0.5] {
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                let corner = |a: f32, b: f32| {
                    let mut p = [0f32; 3];
                    p[axis] = side;
                    p[u] = a;
                    p[w] = b;
                    p
                };
                for p in [corner(-0.5, -0.5), corner(0.5, -0.5), corner(0.5, 0.5), corner(-0.5, -0.5), corner(0.5, 0.5), corner(-0.5, 0.5)] {
                    v.extend(p.iter().map(|f| f.to_bits()));
                }
            }
        }
        v
    }

    /// Spec §3.2 in C: TLAS instances written between the submissions of a recorded list that
    /// builds from them and casts a ray move the hit; more than the maximum is refused.
    #[test]
    fn tlas_instances_from_c() {
        for d in reusable_devices() {
            let device = &d.0;
            if !device.capabilities().raytracing {
                let mut instances = ptr::null_mut();
                assert_eq!(unsafe { compushady_device_create_tlas_instances(&d, 2, &mut instances) }, COMPUSHADY_ERROR_UNSUPPORTED);
                println!("skipped: {:?} has no ray tracing", device.backend());
                continue;
            }
            let vertices = CompushadyResource(gpu_words_with(device, &unit_box(), 0));
            let mut blas = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_blas_triangles(&d, &vertices, 0, 12, 36, ptr::null(), 0, &mut blas) }, COMPUSHADY_OK);
            let tlas = CompushadyTlas(device.create_tlas_with(&cs::TlasDesc { max_instances: 2, flags: cs::AccelFlags::default() }).unwrap());
            let out = gpu_words(device, &[0; 2]);
            let ray = CompushadyCompute(device.create_compute(&cs::shaders::hlsl(RAY_X, "main", "cs_6_5"), cs::ComputeDesc { srv: &[tlas.0.resource()], uav: &[&out], ..Default::default() }).unwrap());
            let mut instances = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_tlas_instances(&d, 0, &mut instances) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_device_create_tlas_instances(&d, 2, &mut instances) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_tlas_instances_max(instances) }, 2);
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_build_tlas_from(list, &tlas, instances, 7) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_build_tlas_from(list, &tlas, instances, COMPUSHADY_BUILD) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &ray, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let recorded = c_finish(list);
            let blases = [blas as *const CompushadyBlas; 3];
            let ids = [5u32; 3];
            assert_eq!(unsafe { compushady_tlas_instances_write(instances, blases.as_ptr(), [0f32; 36].as_ptr(), ids.as_ptr(), ptr::null(), ptr::null(), ptr::null(), 3) }, COMPUSHADY_ERROR_VALUE);
            for x in [2.0f32, 3.0] {
                let transform = [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                assert_eq!(unsafe { compushady_tlas_instances_write(instances, blases.as_ptr(), transform.as_ptr(), ids.as_ptr(), ptr::null(), ptr::null(), ptr::null(), 1) }, COMPUSHADY_OK);
                c_wait(c_submit_recorded(&d, recorded));
                let got: Vec<f32> = read_words(device, &out).into_iter().map(f32::from_bits).collect();
                assert!((got[0] - (x - 0.5)).abs() < 1e-3 && got[1] == 5.0, "{:?}: box at {x}: {got:?}", device.backend());
            }
            unsafe {
                compushady_recorded_list_free(recorded);
                compushady_tlas_instances_free(instances);
                compushady_blas_free(blas);
            }
        }
    }

    /// Spec 2026-12-03-gpu-tlas-transforms §7 test 1 in C: a recorded list copies a transform
    /// from a buffer that an Upload buffer refills between submissions, updates the TLAS and
    /// casts a ray; the hit moves. Its refusals are COMPUSHADY_ERROR_VALUE and `count` 0
    /// succeeds. Then `compushady_tlas_instances_write_range` appends and moves one instance and
    /// keeps the GPU-written one.
    #[test]
    fn tlas_transforms_from_c() {
        for d in reusable_devices() {
            let device = &d.0;
            if !device.capabilities().raytracing {
                let mut instances = ptr::null_mut();
                assert_eq!(unsafe { compushady_device_create_tlas_instances(&d, 2, &mut instances) }, COMPUSHADY_ERROR_UNSUPPORTED);
                println!("skipped: {:?} has no ray tracing", device.backend());
                continue;
            }
            let vertices = CompushadyResource(gpu_words_with(device, &unit_box(), 0));
            let mut blas = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_blas_triangles(&d, &vertices, 0, 12, 36, ptr::null(), 0, &mut blas) }, COMPUSHADY_OK);
            let tlas = CompushadyTlas(device.create_tlas_with(&cs::TlasDesc { max_instances: 2, flags: cs::AccelFlags { allow_update: true, ..Default::default() } }).unwrap());
            let out = gpu_words(device, &[0; 2]);
            let ray = CompushadyCompute(device.create_compute(&cs::shaders::hlsl(RAY_X, "main", "cs_6_5"), cs::ComputeDesc { srv: &[tlas.0.resource()], uav: &[&out], ..Default::default() }).unwrap());
            let mut instances = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_tlas_instances(&d, 2, &mut instances) }, COMPUSHADY_OK);
            let blases = [blas as *const CompushadyBlas; 1];
            let moved = |x: f32| [1.0f32, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let hit = || -> Vec<f32> { read_words(device, &out).into_iter().map(f32::from_bits).collect() };
            let one_shot = |record: &dyn Fn(*mut CompushadyCommandList)| {
                let mut list = ptr::null_mut();
                assert_eq!(unsafe { compushady_device_create_command_list(&d, &mut list) }, COMPUSHADY_OK);
                record(list);
                let mut fence = ptr::null_mut();
                assert_eq!(unsafe { compushady_device_submit(&d, list, &mut fence) }, COMPUSHADY_OK);
                unsafe { compushady_command_list_free(list) };
                c_wait(fence);
            };
            assert_eq!(unsafe { compushady_tlas_instances_write(instances, blases.as_ptr(), moved(2.0).as_ptr(), [5u32].as_ptr(), ptr::null(), ptr::null(), ptr::null(), 1) }, COMPUSHADY_OK);
            one_shot(&|list| assert_eq!(unsafe { compushady_command_list_build_tlas_from(list, &tlas, instances, COMPUSHADY_BUILD) }, COMPUSHADY_OK));
            let upload = CompushadyResource(device.create_buffer(cs::BufferDesc { size: 48, heap_type: cs::HeapType::Upload, ..Default::default() }).unwrap());
            let src = CompushadyResource(gpu_words(device, &[0; 12]));
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list(&d, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_copy(list, &upload, &src, ptr::null()) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, instances, &src, 2, 0, 1) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, instances, &src, 0, 0, 2) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, instances, &src, 0, 2, 1) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, instances, ptr::null(), 0, 0, 1) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, ptr::null(), &src, 0, 0, 1) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, instances, &src, 0, 1, 0) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_write_tlas_transforms(list, instances, &src, 0, 0, 1) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_build_tlas_from(list, &tlas, instances, COMPUSHADY_UPDATE) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &ray, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let recorded = c_finish(list);
            for x in [3.0f32, 7.0, 4.0] {
                let bytes: Vec<u8> = moved(x).iter().flat_map(|f| f.to_le_bytes()).collect();
                assert_eq!(unsafe { compushady_resource_upload(&upload, bytes.as_ptr(), bytes.len(), 0) }, COMPUSHADY_OK);
                c_wait(c_submit_recorded(&d, recorded));
                let got = hit();
                assert!((got[0] - (x - 0.5)).abs() < 1e-3 && got[1] == 5.0, "{:?}: box copied to {x}: {got:?}", device.backend());
            }
            // write_range: no holes, then an appended nearer box, then that box moved past the
            // GPU-written one (at x = 4), which is kept.
            let build_and_trace = |list: *mut CompushadyCommandList| {
                assert_eq!(unsafe { compushady_command_list_build_tlas_from(list, &tlas, instances, COMPUSHADY_BUILD) }, COMPUSHADY_OK);
                assert_eq!(unsafe { compushady_command_list_dispatch(list, &ray, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            };
            let write_range = |first: u32, x: f32| unsafe { compushady_tlas_instances_write_range(instances, first, blases.as_ptr(), moved(x).as_ptr(), [6u32].as_ptr(), ptr::null(), ptr::null(), ptr::null(), 1) };
            assert_eq!(write_range(2, 2.0), COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_tlas_instances_write_range(instances, 0, ptr::null(), ptr::null(), ptr::null(), ptr::null(), ptr::null(), ptr::null(), 0) }, COMPUSHADY_OK);
            assert_eq!(write_range(1, 2.0), COMPUSHADY_OK);
            one_shot(&build_and_trace);
            let got = hit();
            assert!((got[0] - 1.5).abs() < 1e-3 && got[1] == 6.0, "{:?}: appended box at 2: {got:?}", device.backend());
            assert_eq!(write_range(1, 9.0), COMPUSHADY_OK);
            one_shot(&build_and_trace);
            let got = hit();
            assert!((got[0] - 3.5).abs() < 1e-3 && got[1] == 5.0, "{:?}: the GPU-written box at 4: {got:?}", device.backend());
            unsafe {
                compushady_recorded_list_free(recorded);
                compushady_tlas_instances_free(instances);
                compushady_blas_free(blas);
            }
        }
    }

    /// Spec 2026-12-02-async-queues §8 in C: a counter incremented by compute lists on the compute
    /// queue and copied by main lists (`compushady_device_submit` routes them) into slot `i` of a
    /// readback buffer, 32 times back to back with no host wait, then `compushady_device_wait_idle`:
    /// slot `i` holds `i + 1`. Then a recorded compute list, `compushady_queue_wait`, the
    /// refusals, and the capability accessors. Aliased queues pass the same way.
    #[test]
    fn compute_queue_writes_main_reads_from_c() {
        const N: u32 = 32;
        for backend in test_backends() {
            let Ok(device) = cs::Device::best(backend) else { continue };
            let d = CompushadyDevice(device.clone());
            let caps = device.capabilities();
            assert_eq!(unsafe { compushady_device_has_async_compute(&d) }, caps.async_compute as u32);
            assert_eq!(unsafe { compushady_device_has_copy_queue(&d) }, caps.copy_queue as u32);
            assert_eq!(unsafe { compushady_device_has_copy_timestamps(&d) }, caps.copy_timestamps as u32);
            assert_eq!(unsafe { compushady_device_has_async_compute(ptr::null()) }, 0);
            let data = CompushadyResource(gpu_words(&device, &[0]));
            let count = c_compute(&device, COUNT, &[], &[&data.0]);
            let rb = CompushadyResource(device.create_buffer(cs::BufferDesc { size: 4 * N as u64, heap_type: cs::HeapType::Readback, ..Default::default() }).unwrap());
            let (mut compute, mut main, mut bad) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            assert_eq!(unsafe { compushady_device_get_queue(&d, COMPUSHADY_QUEUE_COMPUTE, &mut compute) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_device_get_queue(&d, COMPUSHADY_QUEUE_MAIN, &mut main) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_device_get_queue(&d, 3, &mut bad) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { (compushady_queue_kind(compute), compushady_queue_kind(main)) }, (COMPUSHADY_QUEUE_COMPUTE, COMPUSHADY_QUEUE_MAIN));
            let period = unsafe { compushady_queue_timestamp_period_ns(compute) };
            assert_eq!(period, device.queue(cs::QueueKind::Compute).timestamp_period_ns(), "{}", backend.name());
            let mut fences = Vec::new();
            for i in 0..N {
                let (mut w, mut r, mut fence) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                assert_eq!(unsafe { compushady_device_create_command_list_for(&d, COMPUSHADY_QUEUE_COMPUTE, &mut w) }, COMPUSHADY_OK);
                assert_eq!(unsafe { compushady_command_list_dispatch(w, &count, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
                assert_eq!(unsafe { compushady_queue_submit(compute, w, &mut fence) }, COMPUSHADY_OK);
                fences.push(fence);
                assert_eq!(unsafe { compushady_device_create_command_list_for(&d, COMPUSHADY_QUEUE_MAIN, &mut r) }, COMPUSHADY_OK);
                let mut region: CompushadyCopyRegion = unsafe { std::mem::zeroed() };
                (region.size, region.dst_offset) = (4, 4 * i as u64);
                assert_eq!(unsafe { compushady_command_list_copy(r, &data, &rb, &region) }, COMPUSHADY_OK);
                assert_eq!(unsafe { compushady_device_submit(&d, r, &mut fence) }, COMPUSHADY_OK);
                fences.push(fence);
                unsafe { (compushady_command_list_free(w), compushady_command_list_free(r)) };
            }
            assert_eq!(unsafe { compushady_device_wait_idle(&d) }, COMPUSHADY_OK);
            assert!(fences.iter().all(|f| unsafe { compushady_fence_is_done(*f) } == 1), "{}: wait_idle left a fence pending", backend.name());
            fences.into_iter().for_each(|f| unsafe { compushady_fence_free(f) });
            let got: Vec<u32> = rb.0.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            assert_eq!(got, (1..=N).collect::<Vec<_>>(), "{}", backend.name());

            // A compute list on the main queue is refused, and consumed as by any failed submit.
            let (mut w, mut fence) = (ptr::null_mut(), ptr::null_mut());
            assert_eq!(unsafe { compushady_device_create_command_list_for(&d, 7, &mut w) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_device_create_command_list_for(&d, COMPUSHADY_QUEUE_COMPUTE, &mut w) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_queue_submit(main, w, &mut fence) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_command_list_dispatch(w, &count, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE);
            unsafe { compushady_command_list_free(w) };

            // A recorded compute list: refused by the main queue (and still usable), then
            // submitted on the compute queue and by `compushady_device_submit_recorded`; the main
            // queue waits for the last one explicitly before its copy.
            let mut list = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_reusable_command_list_for(&d, COMPUSHADY_QUEUE_COMPUTE, &mut list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, &count, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            let recorded = c_finish(list);
            assert_eq!(unsafe { compushady_queue_submit_recorded(main, recorded, &mut fence) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_queue_submit_recorded(compute, recorded, &mut fence) }, COMPUSHADY_OK);
            unsafe { compushady_fence_free(fence) };
            let last = c_submit_recorded(&d, recorded);
            assert_eq!(unsafe { compushady_queue_wait(main, last) }, COMPUSHADY_OK);
            let mut r = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_command_list(&d, &mut r) }, COMPUSHADY_OK);
            let mut region: CompushadyCopyRegion = unsafe { std::mem::zeroed() };
            region.size = 4;
            assert_eq!(unsafe { compushady_command_list_copy(r, &data, &rb, &region) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_device_submit(&d, r, &mut fence) }, COMPUSHADY_OK);
            c_wait(fence);
            c_wait(last);
            assert_eq!(&rb.0.readback(0, 0).unwrap()[..4], &(N + 2).to_le_bytes(), "{}", backend.name());
            assert_eq!(unsafe { compushady_queue_wait(main, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
            unsafe {
                compushady_command_list_free(r);
                compushady_recorded_list_free(recorded);
                compushady_queue_free(compute);
                compushady_queue_free(main);
            }
        }
    }

    const COVER_LIBRARY: &str = r#"
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"#;

    /// Spec 2026-12-02 §8 test 9: the C list call and the C one-shot submit launch exactly the
    /// (13, 7, 2) rays at offset 16; a refusal is COMPUSHADY_ERROR_VALUE. The objects are made in
    /// Rust and wrapped in their C handles (Q12).
    #[test]
    fn dispatch_rays_indirect_from_c() {
        if !cs::shaders::dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
        for backend in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)) {
            let Ok(device) = cs::Device::best(backend) else { continue };
            if !device.capabilities().raytracing_pipeline {
                println!("skipped: {} has no ray tracing pipelines", backend.name());
                continue;
            }
            let words = |values: &[u32]| -> cs::Buffer {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let staging = device.create_buffer(cs::BufferDesc { size: bytes.len() as u64, heap_type: cs::HeapType::Upload, ..Default::default() }).unwrap();
                staging.upload(&bytes, 0).unwrap();
                let b = device.create_buffer(cs::BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
                staging.copy_to(&b, &cs::CopyRegion::default()).unwrap();
                b
            };
            let read = |b: &cs::Buffer| -> Vec<u32> {
                let rb = device.create_buffer(cs::BufferDesc { size: b.size(), heap_type: cs::HeapType::Readback, ..Default::default() }).unwrap();
                b.copy_to(&rb, &cs::CopyRegion::default()).unwrap();
                rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
            };
            let want: Vec<u32> = (0..256).map(|i| if i < 182 { i + 1 } else { u32::MAX }).collect();
            let args = CompushadyResource(words(&[0, 0, 0, 0, 13, 7, 2, 0]));
            let dev = CompushadyDevice(device.clone());
            for submit in [false, true] {
                let (cover, dims) = (words(&[u32::MAX; 256]), words(&[u32::MAX; 4]));
                let library = cs::shaders::hlsl(COVER_LIBRARY, "", "lib_6_3");
                let rt = CompushadyRayTracer(device.create_raytracer(&library, cs::RayTracerDesc { raygen: "raygen", uav: &[&cover, &dims], ..Default::default() }).unwrap());
                let mut fence = ptr::null_mut();
                if submit {
                    assert_eq!(unsafe { compushady_raytracer_dispatch_rays_indirect_submit(&rt, &args, 16, ptr::null(), 0, &mut fence) }, COMPUSHADY_OK);
                } else {
                    assert_eq!(unsafe { compushady_raytracer_dispatch_rays_indirect(&rt, &args, 2, ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE);
                    let mut list = ptr::null_mut();
                    assert_eq!(unsafe { compushady_device_create_command_list(&dev, &mut list) }, COMPUSHADY_OK);
                    assert_eq!(unsafe { compushady_command_list_dispatch_rays_indirect(list, &rt, &args, 16, ptr::null(), 0) }, COMPUSHADY_OK);
                    assert_eq!(unsafe { compushady_device_submit(&dev, list, &mut fence) }, COMPUSHADY_OK);
                    unsafe { compushady_command_list_free(list) };
                }
                assert_eq!(unsafe { compushady_fence_wait(fence) }, COMPUSHADY_OK);
                unsafe { compushady_fence_free(fence) };
                assert_eq!(read(&cover), want, "{}: submit {submit}", backend.name());
                assert_eq!(read(&dims), vec![13, 7, 2, u32::MAX], "{}: submit {submit}", backend.name());
            }
        }
    }

    // Bindless gaps (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §7, plan Task 11).

    /// A device of each tested backend, as a C handle, each created once the one before is
    /// dropped.
    fn c_devices() -> impl Iterator<Item = CompushadyDevice> {
        test_backends().into_iter().filter_map(|b| cs::Device::best(b).ok()).map(CompushadyDevice)
    }

    /// `source` compiled through the C API for `device`, and its code, binary type, entry point
    /// and workgroup size as `compushady_shader_info` gives them.
    struct CShader(*mut CompushadyShader);

    impl CShader {
        fn new(device: &CompushadyDevice, source: &str, entry: &CStr, target: &CStr) -> CShader {
            let source = CString::new(source).unwrap();
            let mut shader = ptr::null_mut();
            let code = unsafe { compushady_compile_hlsl(source.as_ptr(), entry.as_ptr(), target.as_ptr(), device.0.shader_binary_type() as u32, &mut shader) };
            assert_eq!(code, COMPUSHADY_OK, "{}", unsafe { CStr::from_ptr(compushady_last_error()) }.to_string_lossy());
            CShader(shader)
        }

        /// `compushady_device_create_compute2` of this shader with `desc`.
        fn compute2(&self, device: &CompushadyDevice, desc: *const CompushadyComputeDesc) -> Result<*mut CompushadyCompute, i32> {
            let s = unsafe { &*self.0 };
            let entry = s.blob.entry_point.as_ref().map(|e| CString::new(e.as_str()).unwrap());
            let mut c = ptr::null_mut();
            let code = unsafe {
                compushady_device_create_compute2(
                    device,
                    s.blob.code.as_ptr(),
                    s.blob.code.len(),
                    s.blob.binary_type as u32,
                    entry.as_ref().map_or(ptr::null(), |e| e.as_ptr()),
                    s.blob.workgroup_size.as_ptr(),
                    desc,
                    &mut c,
                )
            };
            if code == COMPUSHADY_OK { Ok(c) } else { Err(code) }
        }
    }

    impl Drop for CShader {
        fn drop(&mut self) {
            unsafe { compushady_shader_free(self.0) }
        }
    }

    fn compute_desc() -> CompushadyComputeDesc {
        // SAFETY: integers and nullable pointers.
        CompushadyComputeDesc { struct_size: std::mem::size_of::<CompushadyComputeDesc>(), ..unsafe { std::mem::zeroed() } }
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(compushady_last_error()) }.to_string_lossy().into_owned()
    }

    fn c_submit_wait(device: &CompushadyDevice, list: *mut CompushadyCommandList) {
        let mut fence = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_submit(device, list, &mut fence) }, COMPUSHADY_OK, "{}", last_error());
        unsafe { compushady_command_list_free(list) };
        c_wait(fence);
    }

    fn c_list(device: &CompushadyDevice) -> *mut CompushadyCommandList {
        let mut list = ptr::null_mut();
        assert_eq!(unsafe { compushady_device_create_command_list(device, &mut list) }, COMPUSHADY_OK);
        list
    }

    /// `out[push.index] += value` from the dynamic constant buffer at b0.
    const DYNAMIC_ADD: &str = r#"
cbuffer Record : register(b0) { uint value; };
struct Push { uint index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b1);
RWStructuredBuffer<uint> out_buffer : register(u0);
[numthreads(1, 1, 1)]
void main() { out_buffer[push.index] += value; }
"#;

    /// Dynamic constant buffers from C: `compushady_device_create_compute2` with `dynamic_cbv`,
    /// offsets set on the list per dispatch, offset 0 for the one-shot dispatch, and the
    /// refusals.
    #[test]
    fn dynamic_offsets_from_c() {
        for d in c_devices() {
            let backend = d.0.backend();
            if unsafe { compushady_device_has_dynamic_constant_buffers(&d) } == 0 {
                println!("skipped: {backend:?} has no dynamic constant buffers");
                continue;
            }
            let mut records = vec![0u32; 1024];
            for i in 0..16 {
                records[i * 64] = 100 + i as u32;
            }
            let cb = CompushadyResource(gpu_words_with(&d.0, &records, 0));
            let out = CompushadyResource(gpu_words(&d.0, &[0; 16]));
            let shader = CShader::new(&d, DYNAMIC_ADD, c"main", c"cs_6_0");
            let (cbv, uav) = ([&cb as *const CompushadyResource], [&out as *const CompushadyResource]);
            let windows = [16u32];
            let mut desc = compute_desc();
            (desc.cbv, desc.cbv_count, desc.uav, desc.uav_count, desc.push_size) = (cbv.as_ptr(), 1, uav.as_ptr(), 1, 4);
            (desc.dynamic_cbv, desc.dynamic_cbv_count) = (windows.as_ptr(), 1);
            let c = shader.compute2(&d, &desc).unwrap_or_else(|e| panic!("{backend:?}: {e}: {}", last_error()));
            let list = c_list(&d);
            for i in 0..4u32 {
                let offset = [i * 256];
                assert_eq!(unsafe { compushady_command_list_set_dynamic_offsets(list, offset.as_ptr(), 1) }, COMPUSHADY_OK);
                assert_eq!(unsafe { compushady_command_list_dispatch(list, c, 1, 1, 1, i.to_le_bytes().as_ptr(), 4) }, COMPUSHADY_OK, "{}", last_error());
            }
            assert_eq!(unsafe { compushady_command_list_set_dynamic_offsets(list, [100u32].as_ptr(), 1) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: unaligned");
            assert_eq!(unsafe { compushady_command_list_set_dynamic_offsets(list, ptr::null(), 1) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: NULL");
            c_submit_wait(&d, list);
            // One-shot: offset 0.
            assert_eq!(unsafe { compushady_compute_dispatch(c, 1, 1, 1, 5u32.to_le_bytes().as_ptr(), 4) }, COMPUSHADY_OK);
            let mut want = vec![0; 16];
            want[..4].copy_from_slice(&[100, 101, 102, 103]);
            want[5] = 100;
            assert_eq!(read_words(&d.0, &out.0), want, "{backend:?}");
            // A list without offsets (none set, then an empty set) refuses the dispatch.
            let list = c_list(&d);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, c, 1, 1, 1, 0u32.to_le_bytes().as_ptr(), 4) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: no offsets");
            assert_eq!(unsafe { compushady_command_list_set_dynamic_offsets(list, ptr::null(), 0) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, c, 1, 1, 1, 0u32.to_le_bytes().as_ptr(), 4) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: no offsets");
            unsafe { compushady_command_list_free(list) };
            unsafe { compushady_compute_free(c) };
        }
    }

    /// Heap mode: `o[i] = i * 3 + 1` into `ResourceDescriptorHeap[push.out]`.
    const HEAP_WRITE: &str = r#"
struct Push { uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> o = ResourceDescriptorHeap[push.out_index];
    o[id.x] = id.x * 3 + 1;
}
"#;

    /// Slots: `o[i] = s[i] * 2`.
    const SLOT_DOUBLE: &str = r#"
StructuredBuffer<uint> s : register(t0);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { o[id.x] = s[id.x] * 2; }
"#;

    /// Declared heap accesses from C (spec §9 test 2): a heap dispatch writes X, declared Write,
    /// and a slot dispatch then reads it in the same list; the set/clear calls and the
    /// refusals.
    #[test]
    fn heap_accesses_from_c() {
        for d in c_devices() {
            let backend = d.0.backend();
            let mut heap = ptr::null_mut();
            match unsafe { compushady_device_create_descriptor_heap(&d, 8, 0, &mut heap) } {
                COMPUSHADY_OK => {}
                COMPUSHADY_ERROR_UNSUPPORTED => {
                    println!("skipped: {backend:?}: {}", last_error());
                    continue;
                }
                e => panic!("{backend:?}: {e}: {}", last_error()),
            }
            let x = CompushadyResource(gpu_words(&d.0, &[0; 16]));
            let mut index = 0;
            assert_eq!(unsafe { compushady_descriptor_heap_add(heap, 2, &x, &mut index) }, COMPUSHADY_OK);
            let write_shader = CShader::new(&d, HEAP_WRITE, c"main", c"cs_6_6");
            let mut desc = compute_desc();
            (desc.heap, desc.push_size) = (heap, 4);
            let write = match write_shader.compute2(&d, &desc) {
                Ok(c) => c,
                Err(COMPUSHADY_ERROR_UNSUPPORTED) => {
                    println!("skipped: {backend:?}: {}", last_error());
                    unsafe { compushady_descriptor_heap_free(heap) };
                    continue;
                }
                Err(e) => panic!("{backend:?}: {e}: {}", last_error()),
            };
            let out = CompushadyResource(gpu_words(&d.0, &[0; 16]));
            let (srv, uav) = ([&x as *const CompushadyResource], [&out as *const CompushadyResource]);
            let mut desc = compute_desc();
            (desc.srv, desc.srv_count, desc.uav, desc.uav_count) = (srv.as_ptr(), 1, uav.as_ptr(), 1);
            let double = CShader::new(&d, SLOT_DOUBLE, c"main", c"cs_6_0").compute2(&d, &desc).unwrap();

            let list = c_list(&d);
            let accesses = [CompushadyHeapAccess { resource: &x, access: 1 }];
            assert_eq!(unsafe { compushady_command_list_heap_accesses(list, accesses.as_ptr(), 1) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, write, 1, 1, 1, index.to_le_bytes().as_ptr(), 4) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_dispatch(list, double, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK);
            // Sticky declarations, the explicit empty one, and clear.
            assert_eq!(unsafe { compushady_command_list_set_heap_accesses(list, ptr::null(), 0) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_clear_heap_accesses(list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_set_heap_accesses(list, accesses.as_ptr(), 1) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_clear_heap_accesses(list) }, COMPUSHADY_OK);
            let bad = [CompushadyHeapAccess { resource: &x, access: 3 }];
            assert_eq!(unsafe { compushady_command_list_heap_accesses(list, bad.as_ptr(), 1) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: access 3");
            assert_eq!(unsafe { compushady_command_list_heap_accesses(list, ptr::null(), 1) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: NULL");
            let null = [CompushadyHeapAccess { resource: ptr::null(), access: 0 }];
            assert_eq!(unsafe { compushady_command_list_heap_accesses(list, null.as_ptr(), 1) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: NULL resource");
            c_submit_wait(&d, list);
            let want: Vec<u32> = (0..16).map(|i| (i * 3 + 1) * 2).collect();
            assert_eq!(read_words(&d.0, &out.0), want, "{backend:?}");
            unsafe {
                compushady_compute_free(write);
                compushady_compute_free(double);
                compushady_descriptor_heap_free(heap);
            }
        }
    }

    const RAW_WRITE: &str = r#"
RWByteAddressBuffer b : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b.Store(id.x * 4, id.x + 1); }
"#;

    fn view_desc(offset: u64, size: u64) -> CompushadyBufferViewDesc {
        CompushadyBufferViewDesc { struct_size: std::mem::size_of::<CompushadyBufferViewDesc>(), offset, size, stride: 0, format: 0 }
    }

    /// Buffer views from C: a raw view at the device's alignment written by a dispatch stays in
    /// its range; the refusals.
    #[test]
    fn buffer_view_from_c() {
        for d in c_devices() {
            let backend = d.0.backend();
            let b = CompushadyResource(gpu_words(&d.0, &[0xdead_beef; 256]));
            let offset = unsafe { compushady_device_min_buffer_view_offset_alignment(&d) };
            assert!(offset >= 16 && offset.is_power_of_two(), "{backend:?}: {offset}");
            let mut view = ptr::null_mut();
            match unsafe { compushady_buffer_view(&b, &view_desc(offset, 64), &mut view) } {
                COMPUSHADY_OK => {}
                COMPUSHADY_ERROR_UNSUPPORTED => {
                    println!("skipped: {backend:?}: {}", last_error());
                    continue;
                }
                e => panic!("{backend:?}: {e}: {}", last_error()),
            }
            let uav = [view as *const CompushadyResource];
            let mut desc = compute_desc();
            (desc.uav, desc.uav_count) = (uav.as_ptr(), 1);
            let c = CShader::new(&d, RAW_WRITE, c"main", c"cs_6_0").compute2(&d, &desc).unwrap();
            assert_eq!(unsafe { compushady_compute_dispatch(c, 1, 1, 1, ptr::null(), 0) }, COMPUSHADY_OK, "{}", last_error());
            let first = offset as usize / 4;
            let got = read_words(&d.0, &b.0);
            for (i, v) in got.iter().enumerate() {
                let want = if (first..first + 16).contains(&i) { (i - first) as u32 + 1 } else { 0xdead_beef };
                assert_eq!(*v, want, "{backend:?}: word {i}");
            }
            // NULL: the whole buffer; a view of a view, a misaligned offset and a texture are refused.
            let mut whole = ptr::null_mut();
            assert_eq!(unsafe { compushady_buffer_view(&b, ptr::null(), &mut whole) }, COMPUSHADY_OK);
            let mut info: CompushadyResourceInfo = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { compushady_resource_info(whole, &mut info) }, COMPUSHADY_OK);
            assert_eq!(info.size, 1024, "{backend:?}");
            assert_eq!(unsafe { compushady_resource_info(view, &mut info) }, COMPUSHADY_OK);
            assert_eq!(info.size, 64, "{backend:?}");
            let mut bad = ptr::null_mut();
            assert_eq!(unsafe { compushady_buffer_view(view, &view_desc(0, 16), &mut bad) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: view of a view");
            assert_eq!(unsafe { compushady_buffer_view(&b, &view_desc(4, 16), &mut bad) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: offset 4");
            let t = CompushadyResource(d.0.create_texture(cs::TextureDesc::d2(4, 4, cs::Format::R8G8B8A8_UNORM)).unwrap());
            assert_eq!(unsafe { compushady_buffer_view(&t, ptr::null(), &mut bad) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: texture");
            unsafe {
                compushady_compute_free(c);
                compushady_resource_free(view);
                compushady_resource_free(whole);
            }
        }
    }

    /// The size-prefixed descs refuse a `struct_size` smaller than their own, before anything
    /// else is read; NULL descs are the zero defaults.
    #[test]
    fn struct_size_too_small_rejected() {
        let d = CompushadyDevice(cs::Device::best(BackendKind::available()[0]).unwrap());
        let mut handle: *mut c_void = ptr::null_mut();
        let b = CompushadyResource(d.0.create_buffer(cs::BufferDesc { size: 256, ..Default::default() }).unwrap());
        let mut v = view_desc(0, 16);
        v.struct_size -= 1;
        assert_eq!(unsafe { compushady_buffer_view(&b, &v, &mut handle as *mut _ as *mut *mut CompushadyResource) }, COMPUSHADY_ERROR_VALUE);
        assert!(last_error().contains("struct_size"), "{}", last_error());
        let mut c = compute_desc();
        c.struct_size = 8;
        assert_eq!(unsafe { compushady_device_create_compute2(&d, ptr::null(), 0, 1, ptr::null(), ptr::null(), &c, &mut handle as *mut _ as *mut *mut CompushadyCompute) }, COMPUSHADY_ERROR_VALUE);
        assert!(last_error().contains("CompushadyComputeDesc.struct_size is 8"), "{}", last_error());
        // SAFETY: integers, floats and nullable pointers.
        let mut r: CompushadyRayTracerDesc = unsafe { std::mem::zeroed() };
        r.struct_size = std::mem::size_of::<CompushadyRayTracerDesc>() - 8;
        assert_eq!(unsafe { compushady_device_create_raytracer2(&d, ptr::null(), 0, 1, &r, &mut handle as *mut _ as *mut *mut CompushadyRayTracer) }, COMPUSHADY_ERROR_VALUE);
        assert!(last_error().contains("struct_size"), "{}", last_error());
        assert_eq!(unsafe { compushady_device_create_raytracer2(&d, ptr::null(), 0, 1, ptr::null(), &mut handle as *mut _ as *mut *mut CompushadyRayTracer) }, COMPUSHADY_ERROR_VALUE);
        let mut g: CompushadyRasterizerDesc2 = unsafe { std::mem::zeroed() };
        g.struct_size = std::mem::size_of::<CompushadyRasterizerDesc>();
        let out = &mut handle as *mut _ as *mut *mut CompushadyRasterizer;
        assert_eq!(unsafe { compushady_device_create_rasterizer3(&d, ptr::null(), 0, 1, ptr::null(), ptr::null(), 0, 1, ptr::null(), &g, out) }, COMPUSHADY_ERROR_VALUE);
        assert!(last_error().contains("CompushadyRasterizerDesc2.struct_size"), "{}", last_error());
        let none = ptr::null();
        assert_eq!(
            unsafe { compushady_device_create_mesh_rasterizer2(&d, none, 0, 1, ptr::null(), ptr::null(), none, 0, 1, ptr::null(), ptr::null(), none, 0, 1, ptr::null(), &g, out) },
            COMPUSHADY_ERROR_VALUE
        );
        assert!(last_error().contains("CompushadyRasterizerDesc2.struct_size"), "{}", last_error());
        // A bigger struct (a later version's) is read up to this version's fields.
        #[repr(C)]
        struct Later {
            desc: CompushadyBufferViewDesc,
            extra: u64,
        }
        let mut later = Later { desc: view_desc(0, 16), extra: 7 };
        later.desc.struct_size = std::mem::size_of::<Later>();
        let mut view = ptr::null_mut();
        assert_eq!(unsafe { compushady_buffer_view(&b, &later.desc, &mut view) }, COMPUSHADY_OK, "{}", last_error());
        unsafe { compushady_resource_free(view) };
        assert_eq!(later.extra, 7);
    }

    /// A triangle whose long edge crosses the target at a slant, white.
    const MSAA_EDGE: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 1), float2(0.8, -0.6) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target0 { return 1; }
"#;

    /// Multisampling through the C API: the counts, a multisampled target, a pipeline of four
    /// samples, a recorded and a blocking resolve, and the refusals.
    #[test]
    fn msaa_from_c() {
        const RGBA: u32 = cs::Format::R8G8B8A8_UNORM.0;
        for d in c_devices() {
            let backend = d.0.backend();
            if !d.0.capabilities().rasterizer || d.0.create_command_list().is_err() {
                continue;
            }
            let mut counts = 0;
            assert_eq!(unsafe { compushady_device_sample_counts(&d, RGBA, &mut counts) }, COMPUSHADY_OK);
            assert_eq!(counts & 1, 1, "{backend:?}");
            assert_eq!(unsafe { compushady_device_sample_counts(&d, 0, &mut counts) }, COMPUSHADY_OK);
            assert_eq!(counts, 0, "{backend:?}: a format the device lacks");
            let mut multi = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_texture_multisampled(&d, 16, 16, RGBA, 3, &mut multi) }, COMPUSHADY_ERROR_VALUE, "{backend:?}");
            assert_eq!(unsafe { compushady_device_create_texture_multisampled(&d, 16, 16, RGBA, 4, &mut multi) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            let mut samples = 0;
            assert_eq!(unsafe { compushady_resource_samples(multi, &mut samples) }, COMPUSHADY_OK);
            assert_eq!(samples, 4, "{backend:?}");
            let plain = || CompushadyResource(d.0.create_texture(cs::TextureDesc::d2(16, 16, cs::Format::R8G8B8A8_UNORM)).unwrap());
            let (resolved, again) = (plain(), plain());

            let (vs, ps) = (CShader::new(&d, MSAA_EDGE, c"vs", c"vs_6_0"), CShader::new(&d, MSAA_EDGE, c"ps", c"ps_6_0"));
            let formats = [RGBA];
            let pipeline = |samples: u32, struct_size: usize| {
                // SAFETY: integers, floats and nullable pointers.
                let mut desc: CompushadyRasterizerDesc2 = unsafe { std::mem::zeroed() };
                (desc.struct_size, desc.samples) = (struct_size, samples);
                (desc.desc.rtv_formats, desc.desc.rtv_formats_count) = (formats.as_ptr(), 1);
                let (v, p) = unsafe { (&(*vs.0).blob, &(*ps.0).blob) };
                let entry = |b: &cs::ShaderBlob| b.entry_point.as_ref().map(|e| CString::new(e.as_str()).unwrap());
                let (ve, pe) = (entry(v), entry(p));
                let name = |e: &Option<CString>| e.as_ref().map_or(ptr::null(), |e| e.as_ptr());
                let mut r = ptr::null_mut();
                let code = unsafe {
                    compushady_device_create_rasterizer3(&d, v.code.as_ptr(), v.code.len(), v.binary_type as u32, name(&ve), p.code.as_ptr(), p.code.len(), p.binary_type as u32, name(&pe), &desc, &mut r)
                };
                assert_eq!(code, COMPUSHADY_OK, "{backend:?}: {}", last_error());
                r
            };
            let full = std::mem::size_of::<CompushadyRasterizerDesc2>();
            let four = pipeline(4, full);
            // The struct as it was before `samples`: one sample, whatever follows it.
            let one = pipeline(4, std::mem::offset_of!(CompushadyRasterizerDesc2, samples));

            let target = CompushadyColorTarget { view: multi, load: 1, clear: [0.0, 0.0, 0.0, 1.0], store: 1 };
            let pass = CompushadyRenderPassDesc { color: &target, color_count: 1, depth: ptr::null() };
            let list = c_list(&d);
            assert_eq!(unsafe { compushady_command_list_begin_render(list, &pass) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            assert_eq!(unsafe { compushady_command_list_draw(list, one, 3, 1, 0, 0, ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: one sample in a pass of four");
            assert!(last_error().contains("sample"), "{}", last_error());
            assert_eq!(unsafe { compushady_command_list_draw(list, four, 3, 1, 0, 0, ptr::null(), 0) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            assert_eq!(unsafe { compushady_command_list_resolve(list, multi, &resolved) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: resolve in a pass");
            assert_eq!(unsafe { compushady_command_list_end_render(list) }, COMPUSHADY_OK);
            assert_eq!(unsafe { compushady_command_list_resolve(list, multi, &resolved) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            c_submit_wait(&d, list);
            assert_eq!(unsafe { compushady_resource_resolve_to(multi, &again) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            let mut fence = ptr::null_mut();
            assert_eq!(unsafe { compushady_resource_resolve_to_submit(multi, &again, &mut fence) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            c_wait(fence);

            let reds = |t: &CompushadyResource| -> Vec<u8> {
                let rb = d.0.create_buffer(cs::BufferDesc { size: t.0.size(), heap_type: cs::HeapType::Readback, ..Default::default() }).unwrap();
                t.0.copy_to(&rb, &cs::CopyRegion::default()).unwrap();
                rb.readback2d(t.0.row_pitch(), 16, 16, 4).unwrap().chunks(4).map(|p| p[0]).collect()
            };
            let edge = reds(&resolved);
            assert!(edge.iter().any(|v| (1..255).contains(v)) && edge.contains(&0) && edge.contains(&255), "{backend:?}: {edge:?}");
            assert_eq!(reds(&again), edge, "{backend:?}: both resolves");

            // What a multisampled texture refuses says what to do instead.
            assert_eq!(unsafe { compushady_resource_copy_to(multi, &resolved, ptr::null()) }, COMPUSHADY_ERROR_VALUE, "{backend:?}");
            assert!(last_error().contains("resolve it first"), "{}", last_error());
            assert_eq!(unsafe { compushady_resource_resolve_to(&resolved, &again) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: one sample");
            assert_eq!(unsafe { compushady_resource_resolve_to(multi, multi) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: into a multisampled texture");
            unsafe {
                compushady_rasterizer_free(four);
                compushady_rasterizer_free(one);
                compushady_resource_free(multi);
            }
        }
    }

    /// The fields `CompushadyRasterizerDesc2` got after `views` are read by the caller's
    /// `struct_size`: the struct as it was (its padding included) leaves them off, whatever
    /// its bytes say.
    #[test]
    fn later_raster_fields_follow_struct_size() {
        const RGBA: u32 = cs::Format::R8G8B8A8_UNORM.0;
        let old = std::mem::offset_of!(CompushadyRasterizerDesc2, reserved) + 4;
        assert_eq!(old, std::mem::offset_of!(CompushadyRasterizerDesc2, alpha_to_coverage));
        assert_eq!(old % std::mem::align_of::<CompushadyRasterizerDesc2>(), 0, "the old struct ended at its padding");
        for d in c_devices() {
            let backend = d.0.backend();
            let caps = d.0.capabilities();
            if !caps.rasterizer || d.0.create_command_list().is_err() {
                continue;
            }
            assert_eq!(unsafe { compushady_device_has_depth_clamp(&d) }, caps.depth_clamp as u32);
            assert_eq!(unsafe { compushady_device_has_depth_bounds(&d) }, caps.depth_bounds as u32);
            assert_eq!(unsafe { compushady_device_has_conservative_rasterization(&d) }, caps.conservative_rasterization as u32);
            assert_eq!(unsafe { compushady_device_has_density_map(&d) }, caps.density_map as u32);
            assert_eq!(unsafe { compushady_device_has_tessellation(&d) }, caps.tessellation as u32);
            let (vs, ps) = (CShader::new(&d, MSAA_EDGE, c"vs", c"vs_6_0"), CShader::new(&d, MSAA_EDGE, c"ps", c"ps_6_0"));
            let formats = [RGBA];
            let pipeline = |struct_size: usize, set: &dyn Fn(&mut CompushadyRasterizerDesc2)| {
                // SAFETY: integers, floats and nullable pointers.
                let mut desc: CompushadyRasterizerDesc2 = unsafe { std::mem::zeroed() };
                desc.struct_size = struct_size;
                (desc.desc.rtv_formats, desc.desc.rtv_formats_count) = (formats.as_ptr(), 1);
                set(&mut desc);
                let (v, p) = unsafe { (&(*vs.0).blob, &(*ps.0).blob) };
                let entry = |b: &cs::ShaderBlob| b.entry_point.as_ref().map(|e| CString::new(e.as_str()).unwrap());
                let (ve, pe) = (entry(v), entry(p));
                let name = |e: &Option<CString>| e.as_ref().map_or(ptr::null(), |e| e.as_ptr());
                let mut r = ptr::null_mut();
                let code = unsafe {
                    compushady_device_create_rasterizer3(&d, v.code.as_ptr(), v.code.len(), v.binary_type as u32, name(&ve), p.code.as_ptr(), p.code.len(), p.binary_type as u32, name(&pe), &desc, &mut r)
                };
                unsafe { compushady_rasterizer_free(r) };
                code
            };
            let full = std::mem::size_of::<CompushadyRasterizerDesc2>();
            assert_eq!(pipeline(full, &|d| d.alpha_to_coverage = 1), COMPUSHADY_OK, "{backend:?}: {}", last_error());
            // The depth bounds test needs a depth target: the refusal shows the field was read.
            let bounds = if caps.depth_bounds { COMPUSHADY_ERROR_VALUE } else { COMPUSHADY_ERROR_UNSUPPORTED };
            assert_eq!(pipeline(full, &|d| d.depth_bounds = 1), bounds, "{backend:?}: {}", last_error());
            assert_eq!(pipeline(old, &|d| d.depth_bounds = 1), COMPUSHADY_OK, "{backend:?}: the old struct: {}", last_error());
            assert_eq!(pipeline(full, &|d| d.reserved = 0xdead_beef), COMPUSHADY_OK, "{backend:?}: the old padding: {}", last_error());
            if !caps.density_map {
                assert_eq!(pipeline(full, &|d| d.density_map = 1), COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
                assert_eq!(pipeline(std::mem::offset_of!(CompushadyRasterizerDesc2, density_map), &|d| d.density_map = 1), COMPUSHADY_OK, "{backend:?}: {}", last_error());
            }
            // Wireframe is refused with it: the refusal shows the field was read.
            let wire = |d: &mut CompushadyRasterizerDesc2| (d.conservative, d.desc.wireframe) = (1, 1);
            let refused = if caps.conservative_rasterization { COMPUSHADY_ERROR_VALUE } else { COMPUSHADY_ERROR_UNSUPPORTED };
            assert_eq!(pipeline(full, &wire), refused, "{backend:?}: {}", last_error());
            let before = std::mem::offset_of!(CompushadyRasterizerDesc2, conservative);
            assert_eq!(pipeline(before, &|d| d.conservative = 1), COMPUSHADY_OK, "{backend:?}: {}", last_error());
            if caps.conservative_rasterization {
                assert_eq!(pipeline(full, &|d| d.conservative = 1), COMPUSHADY_OK, "{backend:?}: {}", last_error());
            }
            if !caps.depth_clamp {
                assert_eq!(pipeline(full, &|d| d.depth_clamp = 1), COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
            }
            // A stride of 6 is refused: the refusal shows the layouts were read.
            assert_eq!(unsafe { compushady_device_has_vertex_buffers(&d) }, caps.vertex_buffers as u32);
            let layout = CompushadyVertexBufferLayout { attributes: ptr::null(), attributes_count: 0, stride: 6, per_instance: 0, reserved: 0 };
            let odd = |d: &mut CompushadyRasterizerDesc2| (d.vertex_buffers, d.vertex_buffers_count) = (&layout, 1);
            assert_eq!(pipeline(full, &odd), COMPUSHADY_ERROR_VALUE, "{backend:?}: {}", last_error());
            assert_eq!(pipeline(std::mem::offset_of!(CompushadyRasterizerDesc2, vertex_buffers), &odd), COMPUSHADY_OK, "{backend:?}: {}", last_error());
            let attribute = CompushadyVertexAttribute { location: 0, format: 21, offset: 0 };
            let unknown = CompushadyVertexBufferLayout { attributes: &attribute, attributes_count: 1, stride: 16, per_instance: 0, reserved: 0 };
            assert_eq!(pipeline(full, &|d| (d.vertex_buffers, d.vertex_buffers_count) = (&unknown, 1)), COMPUSHADY_ERROR_VALUE, "{backend:?}");
            assert!(last_error().contains("attribute format 21"), "{}", last_error());
        }
    }

    /// Queries, density maps and the sampler flags from C: what a device lacks is
    /// `COMPUSHADY_ERROR_UNSUPPORTED`, and bad arguments are value errors.
    #[test]
    fn queries_and_density_maps_from_c() {
        assert_eq!(compushady_query_result_size(COMPUSHADY_QUERY_OCCLUSION), 8);
        assert_eq!(compushady_query_result_size(COMPUSHADY_QUERY_PIPELINE_STATISTICS), 88);
        assert_eq!(compushady_query_result_size(2), 0);
        for d in c_devices() {
            let backend = d.0.backend();
            let caps = d.0.capabilities();
            assert_eq!(unsafe { compushady_device_has_occlusion_queries(&d) }, caps.occlusion_queries as u32);
            assert_eq!(unsafe { compushady_device_has_frame_pacing(&d) }, caps.frame_pacing as u32);
            assert_eq!(unsafe { compushady_swapchain_wait_frame(ptr::null(), 0, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
            assert_eq!(unsafe { compushady_device_has_pipeline_statistics(&d) }, caps.pipeline_statistics as u32);
            let mut q = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_queries(&d, 2, 1, &mut q) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: kind");
            for (kind, has) in [(COMPUSHADY_QUERY_OCCLUSION, caps.occlusion_queries), (COMPUSHADY_QUERY_PIPELINE_STATISTICS, caps.pipeline_statistics)] {
                if !has {
                    assert_eq!(unsafe { compushady_device_create_queries(&d, kind, 2, &mut q) }, COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
                    continue;
                }
                assert_eq!(unsafe { compushady_device_create_queries(&d, kind, 0, &mut q) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: none");
                assert_eq!(unsafe { compushady_device_create_queries(&d, kind, 2, &mut q) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
                assert_eq!(unsafe { compushady_queries_set_label(q, c"visibility".as_ptr()) }, COMPUSHADY_OK);
                let rb = CompushadyResource(d.0.create_buffer(cs::BufferDesc { size: 256, heap_type: cs::HeapType::Readback, ..Default::default() }).unwrap());
                let list = c_list(&d);
                // Outside a render pass, and never written.
                assert_eq!(unsafe { compushady_command_list_begin_query(list, q, 0) }, COMPUSHADY_ERROR_VALUE, "{backend:?}");
                assert_eq!(unsafe { compushady_command_list_end_query(list, q, 0) }, COMPUSHADY_ERROR_VALUE, "{backend:?}");
                assert_eq!(unsafe { compushady_command_list_resolve_queries(list, q, 0, 2, &rb, 0) }, COMPUSHADY_ERROR_VALUE, "{backend:?}");
                assert!(last_error().contains("never written"), "{}", last_error());
                assert_eq!(unsafe { compushady_command_list_resolve_queries(list, ptr::null(), 0, 2, &rb, 0) }, COMPUSHADY_ERROR_VALUE);
                unsafe {
                    compushady_command_list_free(list);
                    compushady_queries_free(q);
                }
            }

            // SAFETY: integers and floats.
            let mut s: CompushadySamplerDesc = unsafe { std::mem::zeroed() };
            (s.address_mode_u, s.address_mode_v, s.address_mode_w, s.lod_max) = (2, 2, 2, f32::MAX);
            let mut sampler = ptr::null_mut();
            assert_eq!(unsafe { compushady_device_create_sampler3(&d, &s, 2, &mut sampler) }, COMPUSHADY_ERROR_VALUE, "{backend:?}: flags");
            assert_eq!(unsafe { compushady_device_create_sampler3(&d, &s, 0, &mut sampler) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
            unsafe { compushady_sampler_free(sampler) };

            let mut limits: CompushadyDensityMapLimits = unsafe { std::mem::zeroed() };
            let mut map = ptr::null_mut();
            let subsampled = CompushadyTextureDesc { dimension: 2, width: 16, height: 16, depth: 1, slices: 1, mips: 1, format: cs::Format::R8G8B8A8_UNORM.0, sparse: COMPUSHADY_RESOURCE_SUBSAMPLED, mutable_format: 0 };
            if caps.density_map {
                assert_eq!(unsafe { compushady_device_density_map_limits(&d, &mut limits) }, COMPUSHADY_OK);
                assert!(limits.min_texel_width >= 1 && limits.max_texel_width >= limits.min_texel_width, "{backend:?}");
                assert_eq!(unsafe { compushady_device_create_density_map(&d, 0, 4, &mut map) }, COMPUSHADY_ERROR_VALUE);
                assert_eq!(unsafe { compushady_device_create_density_map_array(&d, 4, 4, 0, &mut map) }, COMPUSHADY_ERROR_VALUE);
                assert_eq!(unsafe { compushady_device_create_density_map(&d, 4, 4, &mut map) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
                let densities = [1.0f32; 32];
                assert_eq!(unsafe { compushady_device_upload_densities(&d, map, densities.as_ptr(), 15) }, COMPUSHADY_ERROR_VALUE);
                assert_eq!(unsafe { compushady_device_upload_densities(&d, map, densities.as_ptr(), 16) }, COMPUSHADY_OK, "{backend:?}: {}", last_error());
                unsafe { compushady_resource_free(map) };
            } else {
                assert_eq!(unsafe { compushady_device_density_map_limits(&d, &mut limits) }, COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
                assert_eq!(unsafe { compushady_device_create_density_map(&d, 4, 4, &mut map) }, COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
                let native = cs::NativeResource { version: cs::NATIVE_VERSION, handles: [1, 0], offset: 0, state: COMPUSHADY_NATIVE_STATE_DENSITY_MAP };
                assert_eq!(unsafe { compushady_device_adopt_density_map(&d, &native, 4, 4, &mut map) }, COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
                assert_eq!(unsafe { compushady_device_adopt_density_map(&d, ptr::null(), 4, 4, &mut map) }, COMPUSHADY_ERROR_VALUE, "{backend:?}");
                assert_eq!(unsafe { compushady_device_create_sampler3(&d, &s, COMPUSHADY_SAMPLER_SUBSAMPLED, &mut sampler) }, COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
                assert_eq!(unsafe { compushady_device_create_texture2(&d, &subsampled, ptr::null(), 0, &mut map) }, COMPUSHADY_ERROR_UNSUPPORTED, "{backend:?}");
            }
        }
    }
}
