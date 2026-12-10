//! DLPack export of mapped buffers (CPU memory) and of shared buffers another API mapped
//! (device memory: CUDA).
//!
//! The managed tensor, its shape and what keeps the memory alive are one allocation owned by
//! this library, and the deleter is native code: consumers call it from any thread and while a
//! Python exception is being raised, where a callback into Python could not run safely. The
//! PyCapsule destructor is native for the same reason; it reaches the two CPython functions it
//! needs through pointers the Python module hands over once (`compushady_dlpack_python`).

use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

use compushady as cs;

use super::{Check, CompushadyResource, guard, obj, value_error};

const DL_CPU: i32 = 1;
const DL_FLAG_READ_ONLY: u64 = 1;
const DL_FLAG_IS_COPIED: u64 = 2;

/// The managed tensor is a `DLManagedTensorVersioned` (version 1.0) instead of a `DLManagedTensor`.
pub const COMPUSHADY_DLPACK_VERSIONED: u32 = 1;
/// Flag the memory as read-only (versioned tensors only, unless it is a copy).
pub const COMPUSHADY_DLPACK_READ_ONLY: u32 = 2;
/// Export a copy of the bytes, owned by the tensor, instead of the buffer's memory.
pub const COMPUSHADY_DLPACK_COPY: u32 = 4;

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[repr(C)]
struct DLPackVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
struct DLManagedTensorVersioned {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    flags: u64,
    dl_tensor: DLTensor,
}

enum Managed {
    Legacy(DLManagedTensor),
    Versioned(DLManagedTensorVersioned),
}

/// What the tensor points into: the buffer's mapping (which keeps the buffer), a copy, or
/// the buffer's device memory as another API mapped it (the buffer is kept; the mapping is the
/// caller's, who learns from `Export::users` when no tensor uses it any more).
#[allow(dead_code)]
enum Memory {
    Mapped(cs::Mapped),
    Copy(Vec<u64>),
    Device(cs::Resource),
}

struct Export {
    _memory: Memory,
    _shape: Vec<i64>,
    managed: Managed,
    /// The caller's count of tensors over one device mapping (NULL: none): one less on drop.
    users: *const AtomicI64,
}

static LIVE: AtomicUsize = AtomicUsize::new(0);

impl Drop for Export {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::SeqCst);
        if let Some(users) = unsafe { self.users.as_ref() } {
            users.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// The managed tensor of `memory` at `data`, boxed with what it needs: `*managed` gets it.
#[allow(clippy::too_many_arguments)]
unsafe fn publish(memory: Memory, mut dims: Vec<i64>, data: *mut c_void, device: DLDevice, code: u32, bits: u32, versioned: bool, dl_flags: u64, users: *const AtomicI64, managed: *mut *mut c_void) {
    let tensor = DLTensor {
        data,
        device,
        ndim: dims.len() as i32,
        dtype: DLDataType { code: code as u8, bits: bits as u8, lanes: 1 },
        // The Vec's heap block does not move when the Vec does.
        shape: if dims.is_empty() { std::ptr::null_mut() } else { dims.as_mut_ptr() },
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    };
    let inner = if versioned {
        Managed::Versioned(DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 0 },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(delete_versioned),
            flags: dl_flags,
            dl_tensor: tensor,
        })
    } else {
        Managed::Legacy(DLManagedTensor { dl_tensor: tensor, manager_ctx: std::ptr::null_mut(), deleter: Some(delete_legacy) })
    };
    LIVE.fetch_add(1, Ordering::SeqCst);
    if let Some(users) = unsafe { users.as_ref() } {
        users.fetch_add(1, Ordering::SeqCst);
    }
    let export = Box::into_raw(Box::new(Export { _memory: memory, _shape: dims, managed: inner, users }));
    unsafe {
        *managed = match &mut (*export).managed {
            Managed::Legacy(m) => {
                m.manager_ctx = export as *mut c_void;
                m as *mut DLManagedTensor as *mut c_void
            }
            Managed::Versioned(m) => {
                m.manager_ctx = export as *mut c_void;
                m as *mut DLManagedTensorVersioned as *mut c_void
            }
        };
    }
}

/// The checks of a tensor's type and shape: its dimensions and its size in bytes.
unsafe fn tensor_layout(code: u32, bits: u32, shape: *const i64, ndim: u32) -> Result<(Vec<i64>, u64), i32> {
    if shape.is_null() && ndim != 0 {
        return Err(value_error("unexpected NULL pointer".into()));
    }
    if code > u8::MAX as u32 || bits == 0 || !bits.is_multiple_of(8) || bits > u8::MAX as u32 {
        return Err(value_error(format!("unsupported DLPack data type: code {code}, {bits} bits")));
    }
    if ndim > 64 {
        return Err(value_error(format!("too many dimensions: {ndim}")));
    }
    let dims: Vec<i64> = if ndim == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(shape, ndim as usize) }.to_vec() };
    let mut bytes = (bits / 8) as u64;
    for &d in &dims {
        let d = u64::try_from(d).map_err(|_| value_error(format!("negative dimension: {d}")))?;
        bytes = bytes.checked_mul(d).ok_or_else(|| value_error("the shape is too big".into()))?;
    }
    Ok((dims, bytes))
}

/// A DLPack managed tensor over the device memory of a shared buffer, which another API
/// imported and mapped at `address` (CUDA: the `CUdeviceptr` of the whole buffer): `ndim`
/// dimensions of `shape`, elements of `code` and `bits`, starting `offset` bytes in, on device
/// (`device_type`, `device_id`), e.g. (kDLCUDA, ordinal). `flags`: `COMPUSHADY_DLPACK_VERSIONED`
/// or 0. The tensor keeps the buffer alive until its deleter is called, on any thread. It
/// cannot keep the other API's mapping: `users` (may be NULL) points to an int64 that is one
/// more for every such tensor alive, updated atomically; the caller unmaps once it is 0, and
/// keeps the int64 itself until then.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_dlpack_device(
    resource: *const CompushadyResource,
    address: u64,
    device_type: i32,
    device_id: i32,
    users: *mut i64,
    offset: u64,
    code: u32,
    bits: u32,
    shape: *const i64,
    ndim: u32,
    flags: u32,
    managed: *mut *mut c_void,
) -> i32 {
    guard(|| {
        if managed.is_null() || address == 0 {
            return Err(value_error("unexpected NULL pointer".into()));
        }
        if flags & !COMPUSHADY_DLPACK_VERSIONED != 0 {
            return Err(value_error("device memory is exported as it is: no copy, never read-only".into()));
        }
        if device_type == DL_CPU {
            return Err(value_error("device memory is not on the CPU".into()));
        }
        let (dims, bytes) = unsafe { tensor_layout(code, bits, shape, ndim)? };
        let r = &unsafe { obj(resource)? }.0;
        let len = r.size();
        if !r.info().buffer.is_some_and(|b| b.shared) {
            return Err(value_error("only shared buffers have their device memory mapped by another API".into()));
        }
        if offset > len || bytes > len - offset {
            return Err(value_error(format!("{bytes} bytes at offset {offset} do not fit the {len} bytes of the buffer")));
        }
        let data = (address + offset) as usize as *mut c_void;
        let versioned = flags & COMPUSHADY_DLPACK_VERSIONED != 0;
        // An i64 the caller owns, updated atomically from here on.
        let users = users as *const AtomicI64;
        unsafe { publish(Memory::Device(r.clone()), dims, data, DLDevice { device_type, device_id }, code, bits, versioned, 0, users, managed) };
        Ok(())
    })
}

unsafe extern "C" fn delete_legacy(managed: *mut DLManagedTensor) {
    if let Some(m) = unsafe { managed.as_ref() } {
        let export = m.manager_ctx as *mut Export;
        drop(unsafe { Box::from_raw(export) });
    }
}

unsafe extern "C" fn delete_versioned(managed: *mut DLManagedTensorVersioned) {
    if let Some(m) = unsafe { managed.as_ref() } {
        let export = m.manager_ctx as *mut Export;
        drop(unsafe { Box::from_raw(export) });
    }
}

/// A DLPack managed tensor over the memory of a host-visible buffer (see
/// `compushady_resource_map`): `ndim` dimensions of `shape`, elements of DLPack type `code`
/// and `bits` bits, starting `offset` bytes into the buffer, on device (kDLCPU, 0).
/// `flags` is a combination of `COMPUSHADY_DLPACK_*`. `*managed` receives a
/// `DLManagedTensor*` or, with `COMPUSHADY_DLPACK_VERSIONED`, a `DLManagedTensorVersioned*`.
/// The tensor keeps the buffer alive until its deleter is called, which can happen on any
/// thread; `compushady_resource_free` before that only drops the caller's reference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_dlpack(
    resource: *const CompushadyResource,
    offset: u64,
    code: u32,
    bits: u32,
    shape: *const i64,
    ndim: u32,
    flags: u32,
    managed: *mut *mut c_void,
) -> i32 {
    guard(|| {
        if managed.is_null() {
            return Err(value_error("unexpected NULL pointer".into()));
        }
        let versioned = flags & COMPUSHADY_DLPACK_VERSIONED != 0;
        let copy = flags & COMPUSHADY_DLPACK_COPY != 0;
        let read_only = flags & COMPUSHADY_DLPACK_READ_ONLY != 0 && !copy;
        if read_only && !versioned {
            return Err(value_error("read-only memory needs a versioned DLPack tensor or a copy".into()));
        }
        let (dims, bytes) = unsafe { tensor_layout(code, bits, shape, ndim)? };
        let mapped = unsafe { obj(resource)? }.0.map().check()?;
        let len = mapped.len() as u64;
        if offset > len || bytes > len - offset {
            return Err(value_error(format!("{bytes} bytes at offset {offset} do not fit the {len} bytes of the buffer")));
        }
        let source = unsafe { mapped.as_ptr().add(offset as usize) };
        let (memory, data) = if copy {
            let mut words = vec![0u64; (bytes as usize).div_ceil(8)];
            unsafe { std::ptr::copy_nonoverlapping(source, words.as_mut_ptr() as *mut u8, bytes as usize) };
            let data = words.as_mut_ptr() as *mut c_void;
            (Memory::Copy(words), data)
        } else {
            (Memory::Mapped(mapped), source as *mut c_void)
        };
        let dl_flags = if copy { DL_FLAG_IS_COPIED } else if read_only { DL_FLAG_READ_ONLY } else { 0 };
        unsafe { publish(memory, dims, data, DLDevice { device_type: DL_CPU, device_id: 0 }, code, bits, versioned, if versioned { dl_flags } else { 0 }, std::ptr::null(), managed) };
        Ok(())
    })
}

/// How many tensors made by `compushady_resource_dlpack` and
/// `compushady_resource_dlpack_device` have not been deleted yet.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_dlpack_live() -> u64 {
    LIVE.load(Ordering::SeqCst) as u64
}

/// Call the deleter of any DLPack managed tensor (`versioned` non-zero: a
/// `DLManagedTensorVersioned`), as a consumer does when it is done with it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_dlpack_delete(managed: *mut c_void, versioned: u32) {
    if managed.is_null() {
        return;
    }
    unsafe {
        if versioned != 0 {
            let m = managed as *mut DLManagedTensorVersioned;
            if let Some(deleter) = (*m).deleter {
                deleter(m);
            }
        } else {
            let m = managed as *mut DLManagedTensor;
            if let Some(deleter) = (*m).deleter {
                deleter(m);
            }
        }
    }
}

const NAMES: [&std::ffi::CStr; 4] = [c"dltensor", c"dltensor_versioned", c"used_dltensor", c"used_dltensor_versioned"];

/// The PyCapsule names of DLPack, as strings that live as long as the library: 0 "dltensor",
/// 1 "dltensor_versioned", 2 "used_dltensor", 3 "used_dltensor_versioned"; else NULL.
#[unsafe(no_mangle)]
pub extern "C" fn compushady_dlpack_capsule_name(kind: u32) -> *const c_char {
    NAMES.get(kind as usize).map(|n| n.as_ptr()).unwrap_or(std::ptr::null())
}

type IsValid = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
type GetPointer = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;

static CAPSULE_IS_VALID: AtomicUsize = AtomicUsize::new(0);
static CAPSULE_GET_POINTER: AtomicUsize = AtomicUsize::new(0);

/// Give `compushady_dlpack_capsule_destructor` the addresses of CPython's `PyCapsule_IsValid`
/// and `PyCapsule_GetPointer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_dlpack_python(capsule_is_valid: *const c_void, capsule_get_pointer: *const c_void) {
    CAPSULE_IS_VALID.store(capsule_is_valid as usize, Ordering::SeqCst);
    CAPSULE_GET_POINTER.store(capsule_get_pointer as usize, Ordering::SeqCst);
}

/// A `PyCapsule_Destructor` for DLPack capsules: deletes the tensor of a capsule nobody
/// consumed (one still named "dltensor" or "dltensor_versioned") and leaves a consumed one to
/// its consumer. Runs no Python code, so it is safe while an exception is set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_dlpack_capsule_destructor(capsule: *mut c_void) {
    let (is_valid, get_pointer) = (CAPSULE_IS_VALID.load(Ordering::SeqCst), CAPSULE_GET_POINTER.load(Ordering::SeqCst));
    if capsule.is_null() || is_valid == 0 || get_pointer == 0 {
        return;
    }
    unsafe {
        let is_valid = std::mem::transmute::<usize, IsValid>(is_valid);
        let get_pointer = std::mem::transmute::<usize, GetPointer>(get_pointer);
        for versioned in [0u32, 1] {
            let name = NAMES[versioned as usize].as_ptr();
            if is_valid(capsule, name) != 0 {
                compushady_dlpack_delete(get_pointer(capsule, name), versioned);
                return;
            }
        }
    }
}
