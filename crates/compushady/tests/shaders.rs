use compushady::*;

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn run_fill(device: &Device, shader: &Shader, stride: u32) -> Vec<u32> {
    let uav = device.create_buffer(BufferDesc { size: 16, stride, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let compute = device.create_compute(shader, ComputeDesc { uav: &[&uav], ..Default::default() }).unwrap();
    compute.dispatch(4, 1, 1, &[]).unwrap();
    uav.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn wgsl_fill() {
    for device in devices() {
        let shader = shaders::wgsl(
            "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
             @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] = id.x * 2u + 1u; }",
            "main",
        );
        assert_eq!(run_fill(&device, &shader, 4), vec![1, 3, 5, 7], "{:?}", device.backend());
    }
}

#[test]
fn hlsl_fill() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for device in devices() {
        let shader = shaders::hlsl(
            "RWStructuredBuffer<uint> buf : register(u0);
             [numthreads(1,1,1)] void main(uint3 tid : SV_DispatchThreadID) { buf[tid.x] = tid.x + 10; }",
            "main",
            "cs_6_0",
        );
        assert_eq!(run_fill(&device, &shader, 4), vec![10, 11, 12, 13], "{:?}", device.backend());
    }
}

/// 64 dependent dispatches queued without waiting, then one awaited copy: ordering, in-flight
/// command buffer recycling and fences must all work for the result to be 64.
#[test]
fn async_queue() {
    for device in devices() {
        let shader = shaders::wgsl(
            "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
             @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out[id.x] += 1u; }",
            "main",
        );
        let uav = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let compute = device.create_compute(&shader, ComputeDesc { uav: &[&uav], ..Default::default() }).unwrap();
        let fences: Vec<Fence> = (0..64).map(|_| compute.dispatch_submit(4, 1, 1, &[]).unwrap()).collect();
        pollster::block_on(uav.copy_to_async(&rb, &CopyRegion::default())).unwrap();
        assert!(fences.iter().all(|f| f.is_done()), "{:?}: earlier fences must be done", device.backend());
        let values: Vec<u32> = rb.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(values, vec![64; 4], "{:?}", device.backend());
        // A future for already finished work resolves at once.
        pollster::block_on(fences.into_iter().last().unwrap()).unwrap();
    }
}
