//! 64-bit integers and 64-bit atomics in shaders (spec 2026-12-02-int64-atomics-design §7).
use compushady::*;

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Without DXC these tests cannot run: say so and return true.
fn no_dxc() -> bool {
    if shaders::dxc::available() {
        return false;
    }
    println!("skipped: no dxc");
    true
}

/// Run `shader` over `groups` thread groups with one UAV at u0 holding `init` (structured, 8-byte
/// elements, or a byte-address buffer with `stride` 0), and return the UAV's contents.
fn run(device: &Device, shader: &Shader, init: &[u64], stride: u32, groups: u32) -> Vec<u64> {
    let size = (init.len() * 8) as u64;
    let bytes: Vec<u8> = init.iter().flat_map(|v| v.to_le_bytes()).collect();
    let up = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    let out = device.create_buffer(BufferDesc { size, stride, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    up.upload(&bytes, 0).unwrap();
    up.copy_to(&out, &CopyRegion::default()).unwrap();
    let compute = device.create_compute(shader, ComputeDesc { uav: &[&out], ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
    compute.dispatch(groups, 1, 1, &[]).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Plain 64-bit integer arithmetic, without atomics: DXIL flagged INT64_OPS runs on D3D12 devices
/// with Int64ShaderOps (and on Vulkan with shaderInt64), and is never refused as an atomic.
#[test]
fn int64_arithmetic_without_atomics() {
    if no_dxc() {
        return;
    }
    let source = "RWStructuredBuffer<uint64_t> output : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint64_t a = 0xFFFFFFFFull + id.x;
    output[id.x] = a * 3 + (a >> 31);
}
";
    let shader = shaders::hlsl(source, "main", "cs_6_0");
    let expected: Vec<u64> = (0..4u64).map(|i| (0xFFFF_FFFF + i) * 3 + ((0xFFFF_FFFF + i) >> 31)).collect();
    for device in devices() {
        if !matches!(device.backend(), BackendKind::D3D12 | BackendKind::Vulkan) {
            println!("skipped: {:?} (the test is about D3D12's Int64ShaderOps and Vulkan's shaderInt64)", device.backend());
            continue;
        }
        assert_eq!(run(&device, &shader, &[0; 4], 8, 1), expected, "{:?}", device.backend());
        clean(&device);
    }
}
