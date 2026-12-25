//! A second copy of compushady, statically linked into its own cdylib: test/test_native.py
//! adopts its device and buffer from `compushady_native`, the first copy.

use std::sync::Mutex;

use compushady::*;

struct Copy {
    device: Device,
    buffer: Option<Buffer>,
}

static COPY: Mutex<Option<Copy>> = Mutex::new(None);

fn kind(backend: u32) -> Option<BackendKind> {
    match backend {
        NATIVE_BACKEND_VULKAN => Some(BackendKind::Vulkan),
        NATIVE_BACKEND_D3D12 => Some(BackendKind::D3D12),
        NATIVE_BACKEND_METAL => Some(BackendKind::Metal),
        _ => None,
    }
}

/// Creates this copy's own device and exports it. 0 on success, 8 when that backend is not
/// available here (or cannot export).
///
/// # Safety
/// `native` must point to a writable `NativeDevice`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn adopt_test_open(backend: u32, native: *mut NativeDevice) -> i32 {
    let Some(device) = kind(backend).and_then(|k| Device::discover(k).ok()).and_then(|d| d.into_iter().next()) else { return 8 };
    let Ok(n) = device.export_native() else { return 8 };
    unsafe { native.write(n) };
    *COPY.lock().unwrap() = Some(Copy { device, buffer: None });
    0
}

/// Creates a Default buffer of `count` u32 holding `i * 7` and exports it.
///
/// # Safety
/// `native` must point to a writable `NativeResource`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn adopt_test_buffer(count: u32, native: *mut NativeResource) -> i32 {
    let mut guard = COPY.lock().unwrap();
    let Some(copy) = guard.as_mut() else { return 1 };
    let size = count as u64 * 4;
    let desc = |heap_type| BufferDesc { size, heap_type, stride: 0, format: None, sparse: false, shared: false, index_only: false };
    let mut run = || -> Result<NativeResource> {
        let upload = copy.device.create_buffer(desc(HeapType::Upload))?;
        let words: Vec<u8> = (0..count).flat_map(|i| (i * 7).to_le_bytes()).collect();
        upload.upload(&words, 0)?;
        let b = copy.device.create_buffer(desc(HeapType::Default))?;
        let mut list = copy.device.create_command_list()?;
        list.copy(&upload, &b, &CopyRegion::default())?;
        copy.device.submit(list)?.wait()?;
        let n = b.export_native()?;
        copy.buffer = Some(b);
        Ok(n)
    };
    match run() {
        Ok(n) => {
            unsafe { native.write(n) };
            0
        }
        Err(_) => 2,
    }
}

/// Reads the buffer back on this copy's device: 0 when every word is `i * 7 + 1`, else the first
/// wrong index + 1.
#[unsafe(no_mangle)]
pub extern "C" fn adopt_test_check(count: u32) -> i32 {
    let guard = COPY.lock().unwrap();
    let Some(copy) = guard.as_ref() else { return -1 };
    let Some(b) = copy.buffer.as_ref() else { return -1 };
    let run = || -> Result<Vec<u8>> {
        let readback = copy.device.create_buffer(BufferDesc { size: count as u64 * 4, heap_type: HeapType::Readback, stride: 0, format: None, sparse: false, shared: false, index_only: false })?;
        let mut list = copy.device.create_command_list()?;
        list.copy(b, &readback, &CopyRegion::default())?;
        copy.device.submit(list)?.wait()?;
        readback.readback(count as u64 * 4, 0)
    };
    let Ok(bytes) = run() else { return -2 };
    for i in 0..count {
        let w = u32::from_le_bytes(bytes[i as usize * 4..i as usize * 4 + 4].try_into().unwrap());
        if w != i * 7 + 1 {
            return i as i32 + 1;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn adopt_test_close() {
    *COPY.lock().unwrap() = None;
}
