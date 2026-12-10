//! compushady::utils::hid over the C ABI.

use super::*;
use cs::utils::hid::{self, HidDevice};

struct Entry {
    path: CString,
    name: CString,
    serial: CString,
    vendor_id: u16,
    product_id: u16,
    usage_page: u16,
    usage: u16,
}

pub struct CompushadyHidList(Vec<Entry>);

/// Use it from one thread at a time.
pub struct CompushadyHidDevice(HidDevice);

#[repr(C)]
pub struct CompushadyHidInfo {
    /// What `compushady_utils_hid_open` takes. The strings are UTF-8 and live as long as the
    /// list; `name` and `serial` are empty when unknown.
    pub path: *const c_char,
    pub name: *const c_char,
    pub serial: *const c_char,
    pub vendor_id: u16,
    pub product_id: u16,
    pub usage_page: u16,
    pub usage: u16,
}

/// The HID devices plugged in now.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_enumerate(list: *mut *mut CompushadyHidList) -> i32 {
    guard(|| {
        if list.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let entries = hid::devices().check()?.into_iter().map(|d| Entry {
            path: c_string(&d.path),
            name: c_string(&d.name),
            serial: c_string(&d.serial),
            vendor_id: d.vendor_id,
            product_id: d.product_id,
            usage_page: d.usage_page,
            usage: d.usage,
        });
        unsafe { out(list, CompushadyHidList(entries.collect())) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_list_count(list: *const CompushadyHidList, count: *mut u32) -> i32 {
    guard(|| {
        let n = unsafe { obj(list)? }.0.len();
        unsafe { put(count, n as u32) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_list_get(list: *const CompushadyHidList, index: u32, info: *mut CompushadyHidInfo) -> i32 {
    guard(|| {
        let e = unsafe { obj(list)? }.0.get(index as usize).ok_or_else(|| value_error(format!("HID device index {index} out of range")))?;
        let i = CompushadyHidInfo { path: e.path.as_ptr(), name: e.name.as_ptr(), serial: e.serial.as_ptr(), vendor_id: e.vendor_id, product_id: e.product_id, usage_page: e.usage_page, usage: e.usage };
        unsafe { put(info, i) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_list_destroy(list: *mut CompushadyHidList) {
    unsafe { free(list) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_open(path: *const c_char, device: *mut *mut CompushadyHidDevice) -> i32 {
    guard(|| {
        let path = unsafe { str_arg(path)? };
        if device.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let d = HidDevice::open_path(path).check()?;
        unsafe { out(device, CompushadyHidDevice(d)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_close(device: *mut CompushadyHidDevice) {
    unsafe { free(device) }
}

/// The next input report, if one is waiting: `*count` is its size, or 0. Never blocks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_read(device: *mut CompushadyHidDevice, buffer: *mut u8, size: usize, count: *mut usize) -> i32 {
    guard(|| {
        let d = unsafe { obj_mut(device)? };
        unsafe { put(count, 0)? };
        let n = d.0.read(unsafe { bytes_mut_arg(buffer, size) }).check()?;
        unsafe { put(count, n) }
    })
}

/// Send an output report. Its first byte is the report id, 0 when the device has none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_write(device: *mut CompushadyHidDevice, data: *const u8, size: usize, count: *mut usize) -> i32 {
    guard(|| {
        let d = unsafe { obj_mut(device)? };
        unsafe { put(count, 0)? };
        let n = d.0.write(unsafe { bytes_arg(data, size) }).check()?;
        unsafe { put(count, n) }
    })
}

/// Read the feature report whose id is in `buffer[0]`; `*count` is its size, id included.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_get_feature(device: *mut CompushadyHidDevice, buffer: *mut u8, size: usize, count: *mut usize) -> i32 {
    guard(|| {
        let d = unsafe { obj_mut(device)? };
        unsafe { put(count, 0)? };
        let n = d.0.get_feature(unsafe { bytes_mut_arg(buffer, size) }).check()?;
        unsafe { put(count, n) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_hid_send_feature(device: *mut CompushadyHidDevice, data: *const u8, size: usize) -> i32 {
    guard(|| unsafe { obj_mut(device)? }.0.send_feature(unsafe { bytes_arg(data, size) }).check())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists() {
        let mut l = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_hid_enumerate(&mut l) }, COMPUSHADY_OK);
        let mut count = u32::MAX;
        assert_eq!(unsafe { compushady_utils_hid_list_count(l, &mut count) }, COMPUSHADY_OK);
        let mut info: CompushadyHidInfo = unsafe { std::mem::zeroed() };
        for i in 0..count {
            assert_eq!(unsafe { compushady_utils_hid_list_get(l, i, &mut info) }, COMPUSHADY_OK);
            assert!(!info.path.is_null() && !info.name.is_null() && !info.serial.is_null());
        }
        assert_eq!(unsafe { compushady_utils_hid_list_get(l, count, &mut info) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_list_get(l, 0, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_list_count(l, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_list_count(ptr::null(), &mut count) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_list_get(ptr::null(), 0, &mut info) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_hid_list_destroy(l) };
    }

    #[test]
    fn bad_arguments() {
        let mut d = ptr::null_mut();
        let mut n = 0usize;
        let mut buf = [0u8; 8];
        assert_eq!(unsafe { compushady_utils_hid_open(c"no/such/device".as_ptr(), &mut d) }, COMPUSHADY_ERROR_IO);
        assert_eq!(unsafe { compushady_utils_hid_open(ptr::null(), &mut d) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_open(c"x".as_ptr(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert!(d.is_null());
        assert_eq!(unsafe { compushady_utils_hid_enumerate(ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_read(d, buf.as_mut_ptr(), 8, &mut n) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_write(d, buf.as_ptr(), 8, &mut n) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_get_feature(d, buf.as_mut_ptr(), 8, &mut n) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_send_feature(d, buf.as_ptr(), 8) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_read(d, buf.as_mut_ptr(), 8, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_write(d, buf.as_ptr(), 8, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_hid_get_feature(d, buf.as_mut_ptr(), 8, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_hid_close(d) };
        unsafe { compushady_utils_hid_list_destroy(ptr::null_mut()) };
    }
}
