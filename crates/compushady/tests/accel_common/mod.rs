//! Helpers of the acceleration structure tests.
#![allow(dead_code)]
use compushady::*;

pub fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Fails on validation reports (debug devices only), as tests/raytracing.rs.
pub fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Devices with inline ray tracing, when DXC is there; says why others are skipped.
pub fn rt_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            let ok = d.capabilities().raytracing;
            if !ok {
                println!("skipped: {:?} has no ray tracing", d.backend());
            }
            ok
        })
        .collect()
}

pub fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size) }.to_vec()
}

/// A GPU buffer holding `data` (`stride` 0: a raw buffer).
pub fn gpu_buffer(device: &Device, data: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

pub fn words_of(device: &Device, out: &Buffer) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: out.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| c.try_into().unwrap()).collect()
}

pub fn floats_of(device: &Device, out: &Buffer) -> Vec<f32> {
    words_of(device, out).into_iter().map(f32::from_le_bytes).collect()
}

/// Intersection results (`t`, barycentrics) are not bit-exact across vendors and Metal's
/// emulation: compare them within 1e-5. Integer-valued fields (ids, kinds) stay exact.
pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5), "{what}: {got:?}, expected {want:?}");
}
