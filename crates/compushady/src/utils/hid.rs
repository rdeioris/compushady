//! Raw HID: list devices, open one, read and write its reports. What the bytes mean is up to
//! the caller. Opening a device on Linux (`/dev/hidraw*`) usually needs a udev rule.

use crate::{Error, Result};
use hidapi::{HidApi, HidError};
use std::ffi::CString;
use std::sync::Mutex;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HidInfo {
    /// What opens it; only meaningful to this system.
    pub path: String,
    pub vendor_id: u16,
    pub product_id: u16,
    pub usage_page: u16,
    pub usage: u16,
    /// Empty when unknown, like `serial`.
    pub name: String,
    pub serial: String,
}

fn io(what: &str, e: HidError) -> Error {
    Error::Io(format!("{what}: {e}"))
}

/// hidapi lists every device when its context is made (100 ms is common): make it once.
fn with_api<T>(f: impl FnOnce(&mut HidApi) -> Result<T>) -> Result<T> {
    static API: Mutex<Option<HidApi>> = Mutex::new(None);
    let mut api = API.lock().unwrap_or_else(|e| e.into_inner());
    if api.is_none() {
        *api = Some(HidApi::new().map_err(|e| io("hidapi", e))?);
    }
    f(api.as_mut().unwrap())
}

/// The HID devices plugged in now. A device with several functions is listed once for each.
pub fn devices() -> Result<Vec<HidInfo>> {
    with_api(|api| {
        api.refresh_devices().map_err(|e| io("listing HID devices", e))?;
        let text = |s: Option<&str>| s.unwrap_or_default().to_string();
        Ok(api
            .device_list()
            .map(|d| HidInfo {
                path: d.path().to_string_lossy().into_owned(),
                vendor_id: d.vendor_id(),
                product_id: d.product_id(),
                usage_page: d.usage_page(),
                usage: d.usage(),
                name: text(d.product_string()),
                serial: text(d.serial_number()),
            })
            .collect())
    })
}

/// An open HID device. The first byte of a report given to `write`, `get_feature` or
/// `send_feature` is the report id, 0 when the device has none.
pub struct HidDevice {
    device: hidapi::HidDevice,
    path: String,
}

impl HidDevice {
    pub fn open(info: &HidInfo) -> Result<HidDevice> {
        HidDevice::open_path(&info.path)
    }

    pub fn open_path(path: &str) -> Result<HidDevice> {
        let c = CString::new(path).map_err(|_| Error::Value("a NUL in a HID device path".into()))?;
        let device = with_api(|api| api.open_path(&c).map_err(|e| io(path, e)))?;
        Ok(HidDevice { device, path: path.to_string() })
    }

    fn check<T>(&self, r: hidapi::HidResult<T>) -> Result<T> {
        r.map_err(|e| io(&self.path, e))
    }

    /// The next input report, if one is waiting: its size, or 0. Starts with the report id
    /// only if the device uses them. Never blocks.
    pub fn read(&self, buf: &mut [u8]) -> Result<usize> {
        not_empty(buf)?;
        self.check(self.device.read_timeout(buf, 0))
    }

    /// Send an output report; returns its size.
    pub fn write(&self, report: &[u8]) -> Result<usize> {
        not_empty(report)?;
        // hidapi's own count is the padded size, or 0, on Windows.
        self.check(self.device.write(report)).map(|_| report.len())
    }

    /// Read the feature report whose id is in `buf[0]`; returns its size, id included.
    pub fn get_feature(&self, buf: &mut [u8]) -> Result<usize> {
        not_empty(buf)?;
        self.check(self.device.get_feature_report(buf)).map(|n| n.min(buf.len()))
    }

    pub fn send_feature(&self, report: &[u8]) -> Result<()> {
        not_empty(report)?;
        self.check(self.device.send_feature_report(report))
    }
}

fn not_empty(buf: &[u8]) -> Result<()> {
    if buf.is_empty() { Err(Error::Value("an empty HID report buffer".into())) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_and_refuses() {
        for d in devices().unwrap() {
            assert!(!d.path.is_empty());
        }
        match HidDevice::open_path("no/such/device").err() {
            Some(Error::Io(m)) => assert!(m.starts_with("no/such/device: "), "{m}"),
            other => panic!("{other:?}"),
        }
        assert!(matches!(HidDevice::open_path("a\0b"), Err(Error::Value(_))));
        assert!(matches!(not_empty(&[]), Err(Error::Value(_))));
    }
}
