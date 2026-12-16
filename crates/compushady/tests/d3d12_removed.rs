//! A D3D12 device really removed (`ID3D12Device5::RemoveDevice`, this process only): the backend
//! keeps a reference to each adapter's device (`keep_device`), and a removed one must not stop
//! the adapter from giving a new device that works.
#![cfg(all(windows, feature = "d3d12"))]
use compushady::*;
use windows::Win32::Graphics::Direct3D12::ID3D12Device5;
use windows::core::Interface;

const DOUBLE: &str = "RWByteAddressBuffer o : register(u0); [numthreads(8, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { o.Store(t.x * 4, t.x * 2); }";

fn works(device: &Device) {
    let out = device.create_buffer(BufferDesc { size: 32, ..Default::default() }).unwrap();
    let back = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let c = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(1, 1, 1, &[]).unwrap();
    out.copy_to(&back, &CopyRegion::default()).unwrap();
    let bytes = back.readback(32, 0).unwrap();
    let got: Vec<u32> = bytes.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(got, [0, 2, 4, 6, 8, 10, 12, 14]);
}

#[test]
fn a_removed_device_is_replaced() {
    for round in 0..3 {
        let Some(device) = BackendKind::for_tests().contains(&BackendKind::D3D12).then(|| Device::best(BackendKind::D3D12).ok()).flatten() else {
            println!("skipped: no D3D12");
            return;
        };
        works(&device);
        let raw = device.export_native().unwrap().handles[0] as *mut std::ffi::c_void;
        // SAFETY: the device is alive, and borrowed.
        let d5: ID3D12Device5 = unsafe { windows::Win32::Graphics::Direct3D12::ID3D12Device::from_raw_borrowed(&raw) }.unwrap().cast().unwrap();
        unsafe { d5.RemoveDevice() };
        drop(d5);
        let lost = device.create_buffer(BufferDesc { size: 1 << 20, ..Default::default() });
        assert!(lost.is_err(), "round {round}: a removed device still makes buffers");
        drop(device);
    }
}
