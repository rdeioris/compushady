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

/// `Device::open`: the adapter of a LUID, or of an index, alone; an unknown LUID is
/// `Error::Value`. Prints how long it takes next to `discover`, in a fresh order each time so
/// neither pays the driver's first load for the other.
#[test]
fn open_one_adapter() {
    for kind in BackendKind::available() {
        let all = discovered(kind);
        for (index, d) in all.iter().enumerate() {
            let info = d.info();
            if let Some(luid) = info.luid {
                let opened = Device::open(kind, luid).unwrap_or_else(|e| panic!("{kind:?} {}: {e}", info.name));
                assert_eq!(opened.info().luid, Some(luid));
                assert_eq!((opened.info().vendor_id, opened.info().device_id), (info.vendor_id, info.device_id));
                // wgpu lists one adapter once per API it reaches it through (Vulkan, DX12).
                let same = Device::discover_with(kind, BackendOptions { adapter: Some(AdapterSelector::Luid(luid)), ..Default::default() }).unwrap();
                assert!(!same.is_empty() && same.iter().all(|d| d.info().luid == Some(luid)), "{kind:?}: {} devices", same.len());
                if kind != BackendKind::Wgpu {
                    assert_eq!(same.len(), 1, "{kind:?}");
                }
            }
            // Indices are the API's enumeration order, discover's when every adapter qualifies.
            if let Ok(by_index) = Device::open_with(kind, AdapterSelector::Index(index as u32), BackendOptions::default()) {
                println!("{kind:?} index {index}: {} (discover: {})", by_index.info().name, info.name);
            }
        }
        let unknown = Device::open(kind, [0xfe, 0xca, 0xad, 0xde, 0x11, 0x22, 0x33, 0x44]);
        assert!(matches!(unknown, Err(Error::Value(_))), "{kind:?}: {unknown:?}");
        assert!(Device::open_with(kind, AdapterSelector::Index(1000), BackendOptions::default()).is_err());
        let Some(luid) = Device::pick_best(all).ok().and_then(|d| d.info().luid) else { continue };
        // Logical devices open on first use: time discovery plus the first buffer.
        let first_use = |d: &Device| d.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
        let t = std::time::Instant::now();
        let d = Device::open(kind, luid).unwrap();
        first_use(&d);
        let open = t.elapsed();
        drop(d);
        let t = std::time::Instant::now();
        let d = Device::pick_best(Device::discover(kind).unwrap()).unwrap();
        first_use(&d);
        let discover = t.elapsed();
        println!("{kind:?}: open {open:?}, discover + pick {discover:?}");
    }
}
