//! The D3D12 Agility SDK: a newer D3D12 runtime (`D3D12Core.dll`) than the one Windows ships,
//! which only an application that asks for it gets. compushady asks when
//! `COMPUSHADY_D3D12_SDK` names a folder holding the SDK's `D3D12Core.dll` (its
//! `build/native/bin/x64`): every device is then created through an `ID3D12DeviceFactory` on
//! that runtime, which is what Shader Model 6.9 (Shader Execution Reordering among others)
//! needs. A `d3d10warp.dll` in the same folder (the `Microsoft.Direct3D.WARP` package's) is
//! loaded first, so the WARP adapter is that one and not Windows' own.
//!
//! Unset, devices come from `D3D12CreateDevice`, Windows' runtime, as always.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::IDXGIAdapter1;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::{HSTRING, PCSTR, s};

/// The environment variable naming the SDK's folder.
pub(crate) const ENV: &str = "COMPUSHADY_D3D12_SDK";

pub(crate) struct Sdk {
    pub(crate) factory: ID3D12DeviceFactory,
}

// The factory is free-threaded, as every D3D12 object.
unsafe impl Send for Sdk {}
unsafe impl Sync for Sdk {}

static SDK: OnceLock<std::result::Result<Option<Sdk>, String>> = OnceLock::new();

/// The SDK devices are created on, `None` without `COMPUSHADY_D3D12_SDK`; an error when it is
/// set and the SDK cannot be loaded (rather than Windows' runtime in its place, silently).
pub(crate) fn sdk() -> std::result::Result<Option<&'static Sdk>, String> {
    SDK.get_or_init(load).as_ref().map(Option::as_ref).map_err(Clone::clone)
}

fn load() -> std::result::Result<Option<Sdk>, String> {
    let Some(folder) = std::env::var_os(ENV).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let folder = std::path::PathBuf::from(folder);
    let fail = |what: &str| format!("{ENV}={}: {what}", folder.display());
    let core = folder.join("D3D12Core.dll");
    if !core.is_file() {
        return Err(fail("no D3D12Core.dll there (the Agility SDK's build/native/bin/x64)"));
    }
    unsafe {
        let warp = folder.join("d3d10warp.dll");
        if warp.is_file() {
            // Loaded for good: D3D12 looks WARP up by name, and finds this one loaded.
            LoadLibraryW(&HSTRING::from(warp.as_os_str())).map_err(|e| fail(&format!("cannot load d3d10warp.dll: {e}")))?;
        }
        let module = LoadLibraryW(&HSTRING::from(core.as_os_str())).map_err(|e| fail(&format!("cannot load D3D12Core.dll: {e}")))?;
        let version = GetProcAddress(module, s!("D3D12SDKVersion")).ok_or_else(|| fail("D3D12Core.dll exports no D3D12SDKVersion"))?;
        // `D3D12SDKVersion` of the SDK's D3D12Core.dll (621 for 1.621.0).
        let version = *(version as *const u32);
        let configuration: ID3D12SDKConfiguration1 = {
            let mut c: Option<ID3D12SDKConfiguration1> = None;
            D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut c).map_err(|e| fail(&format!("no ID3D12SDKConfiguration1 (Windows 10 before 20H2?): {e}")))?;
            c.ok_or_else(|| fail("no ID3D12SDKConfiguration1"))?
        };
        // The folder, as the runtime takes it: an ANSI path ending in a separator.
        let mut path = folder.to_str().ok_or_else(|| fail("the path must be valid Unicode"))?.to_string();
        if !path.ends_with(['\\', '/']) {
            path.push('\\');
        }
        let path = std::ffi::CString::new(path).map_err(|_| fail("the path holds a nul"))?;
        let factory: ID3D12DeviceFactory = configuration
            .CreateDeviceFactory(version, PCSTR(path.as_ptr() as *const u8))
            .map_err(|e| fail(&format!("D3D12 refused SDK {version}: {e}")))?;
        Ok(Some(Sdk { factory }))
    }
}

/// `D3D12CreateDevice`, on the SDK when there is one. With `device` None it only says whether
/// the adapter can (no device is created).
pub(crate) unsafe fn create_device(adapter: &IDXGIAdapter1, device: Option<&mut Option<ID3D12Device>>) -> windows::core::Result<()> {
    let sdk = sdk().map_err(|e| windows::core::Error::new(windows::Win32::Foundation::E_FAIL, e))?;
    let out = device.map_or(std::ptr::null_mut(), |d| d as *mut Option<ID3D12Device>);
    unsafe {
        match sdk {
            Some(sdk) => sdk.factory.CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, out),
            None => D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, out),
        }
    }
}

/// A debug interface (`ID3D12Debug`, DRED settings): the SDK's when there is one, whose
/// devices only it reaches.
pub(crate) fn debug_interface<T: windows::core::Interface>(clsid: &windows::core::GUID) -> Option<T> {
    match sdk() {
        Ok(Some(sdk)) => unsafe { sdk.factory.GetConfigurationInterface(clsid) }.ok(),
        Ok(None) => {
            let mut d: Option<T> = None;
            unsafe { D3D12GetDebugInterface(&mut d) }.ok()?;
            d
        }
        Err(_) => None,
    }
}
