//! `DeviceInfo::luid`: the same GPU has the same LUID on every backend that reports one, and on
//! D3D12 it is the device's own `GetAdapterLuid`.

use compushady::*;

fn discovered(kind: BackendKind) -> Vec<Device> {
    if !BackendKind::available().contains(&kind) {
        return Vec::new();
    }
    Device::discover(kind).unwrap_or_default()
}

#[test]
fn luids_agree_across_backends() {
    let d3d12 = discovered(BackendKind::D3D12);
    for d in &d3d12 {
        assert!(d.info().luid.is_some(), "D3D12 adapter {} has no LUID", d.info().name);
    }
    let mut seen: Vec<[u8; 8]> = d3d12.iter().filter_map(|d| d.info().luid).collect();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), d3d12.len(), "D3D12 LUIDs are unique");
    let mut matched = 0;
    for kind in [BackendKind::Vulkan, BackendKind::Wgpu] {
        for d in discovered(kind) {
            let i = d.info();
            let Some(luid) = i.luid else {
                println!("{kind:?} {}: no LUID", i.name);
                continue;
            };
            println!("{kind:?} {}: LUID {luid:02x?}", i.name);
            if d3d12.is_empty() || !i.is_hardware {
                continue;
            }
            // On Windows every hardware adapter is a DXGI adapter too: same LUID, same ids.
            let twin = d3d12.iter().find(|t| t.info().luid == Some(luid)).unwrap_or_else(|| panic!("{kind:?} {} has a LUID no D3D12 adapter has", i.name));
            assert_eq!((twin.info().vendor_id, twin.info().device_id), (i.vendor_id, i.device_id), "{}", i.name);
            matched += 1;
        }
    }
    if !d3d12.is_empty() && cfg!(windows) {
        let vulkan_hw = discovered(BackendKind::Vulkan).iter().filter(|d| d.info().is_hardware).count();
        assert!(matched >= vulkan_hw, "every hardware Vulkan device has a LUID on Windows");
    }
}

#[cfg(all(windows, feature = "d3d12"))]
#[test]
fn d3d12_luid_is_the_adapter_luid() {
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::core::Interface;
    for d in discovered(BackendKind::D3D12) {
        let Ok(native) = d.export_native() else { continue };
        let raw = native.handles[0] as usize as *mut std::ffi::c_void;
        let device = unsafe { ID3D12Device::from_raw_borrowed(&raw) }.unwrap();
        let luid = unsafe { device.GetAdapterLuid() };
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
        bytes[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
        assert_eq!(d.info().luid, Some(bytes), "{}", d.info().name);
    }
}
