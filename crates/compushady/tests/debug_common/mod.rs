//! Helpers of the timestamp, label, group, device-loss and indirect ray tests.
#![allow(dead_code)]
use compushady::*;

pub fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Fails on validation reports (debug devices only), as tests/raytracing.rs.
pub fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    let known_false = old_layer_false;
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// A false report of a validation layer older than the Windows SDK's (1.4.363); none for newer
/// layers. The Mac's SDK is still 1.3.280.
/// - Up to 1.4.328 (1.3.280 included): a false VUID-VkWriteDescriptorSet-dstSet-04611 for heap and
///   bindless pipelines (the mutable type lists looked up by binding number: vulkan/heap.rs and
///   bindless_layout in vulkan/compute.rs).
/// - 1.3.280: a false None-08608 when begin_render's viewport, scissor and blend constants precede
///   a compute or ray tracing bind (it clears its set-since-bind bits only on a graphics bind).
///   Only the compute and ray tracing bind points' commands: on draws, 08608 is a real check.
/// - 1.3.280: a write-after-write between two VK_AMD_buffer_marker writes (the breadcrumbs),
///   which VK_AMD_buffer_marker orders (same or earlier stage); 1.4.341 doesn't report them.
/// - 1.3.280: the cross-queue hazards of `old_layer_cross_queue`.
pub fn old_layer_false(m: &str) -> bool {
    const FALSE_08608: &[&str] = &["VUID-vkCmdTraceRaysKHR-None-08608", "VUID-vkCmdTraceRaysIndirectKHR-None-08608", "VUID-vkCmdDispatch-None-08608", "VUID-vkCmdDispatchIndirect-None-08608", "VUID-vkCmdDispatchBase-None-08608"];
    let up_to = |minor: u32, patch: u32| validation_layer_version().is_some_and(|v| v <= (1 << 22) | (minor << 12) | patch);
    let amd_markers = || m.contains("SYNC-HAZARD-WRITE-AFTER-WRITE") && m.contains("vkCmdWriteBufferMarkerAMD():") && m.contains("command: vkCmdWriteBufferMarkerAMD,");
    (m.contains("VUID-VkWriteDescriptorSet-dstSet-04611") && up_to(4, 328)) || ((FALSE_08608.iter().any(|v| m.contains(v)) || amd_markers()) && up_to(3, 280)) || old_layer_cross_queue(m)
}

/// The `specVersion` of the validation layer the Vulkan loader offers (`None`: no loader or no
/// layer; read once).
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn validation_layer_version() -> Option<u32> {
    static VERSION: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| unsafe {
        let entry = ash::Entry::load().ok()?;
        let layers = entry.enumerate_instance_layer_properties().ok()?;
        layers.iter().find(|l| l.layer_name_as_c_str() == Ok(c"VK_LAYER_KHRONOS_validation")).map(|l| l.spec_version)
    })
}

#[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
fn validation_layer_version() -> Option<u32> {
    None
}

/// A cross-queue hazard that validation layer 1.3.280 (the Mac's SDK) reports although a
/// timeline semaphore wait orders the two accesses (spec 2026-12-02-async-queues §12,
/// "Validation"): its synchronization validation ignores the wait (traced on
/// queues::depth_to_compute: the compute read is reported as racing the render pass the same
/// submission waits for), and reports concurrent_reads, copy_list_uploads and depth_to_compute.
/// Only for a layer of 1.3.280 or older, and only a `*-RACING-*` hazard (the cross-queue kind)
/// whose prior access is on another queue than the submission's. Whether a wait really sits
/// between them the message can't tell: the core inserts one for every such hazard, the queue
/// tests check the data each iteration, and layer 1.4.341 (Linux), which honours the waits,
/// stays unfiltered and is the proof.
fn old_layer_cross_queue(m: &str) -> bool {
    const LAST_FALSE: u32 = (1 << 22) | (3 << 12) | 280; // VK_MAKE_API_VERSION(0, 1, 3, 280)
    if !validation_layer_version().is_some_and(|v| v <= LAST_FALSE) || !m.contains("SYNC-HAZARD-") || !m.contains("-RACING-") {
        return false;
    }
    // "Object 0: handle = 0x…, type = VK_OBJECT_TYPE_QUEUE" is the submitting queue; the prior
    // access names its own after "Access info (… queue: VkQueue 0x…".
    let hex_after = |s: &str, key: &str| s.find(key).map(|i| s[i + key.len()..].chars().take_while(|c| c.is_ascii_hexdigit() || *c == 'x').collect::<String>());
    let submitting = m.find("type = VK_OBJECT_TYPE_QUEUE").and_then(|end| hex_after(&m[..end], "Object 0: handle = "));
    let prior = m.find("Access info (prior_usage:").and_then(|i| hex_after(&m[i..], "queue: VkQueue "));
    matches!((submitting, prior), (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() && a != b)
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

/// A compute loop of about 2 ms on a desktop GPU: one dependent chain of `ITER` multiply-adds
/// per thread (64 groups of 64 threads, all resident at once).
pub const LONG: &str = r#"
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint v = data[id.x] + id.x;
    for (uint i = 0; i < ITER; i++)
        v = v * 1664525u + 1013904223u;
    data[id.x] = v;
}
"#;

/// Iterations of `LONG` (64 groups of it) that take about 50 ms: on a desktop GPU, and on an M2
/// Pro, which needs 400 ms for the desktop's.
pub const LONG_50_MS: u32 = if cfg!(target_vendor = "apple") { 3 << 20 } else { 25 << 20 };

/// Held by the tests that keep the GPU busy on purpose, for the whole test: run together, their
/// work adds up, and macOS kills command buffers that hold up its screen ("Impacting
/// Interactivity": a lost device, or on wgpu results that are silently missing).
pub fn busy_gpu() -> std::sync::MutexGuard<'static, ()> {
    static BUSY: std::sync::Mutex<()> = std::sync::Mutex::new(());
    BUSY.lock().unwrap_or_else(|e| e.into_inner())
}

/// The long loop and its 64 * 64 uint buffer; `None` without DXC.
pub fn long_compute(device: &Device, iterations: u32) -> Option<(Compute, Buffer)> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return None;
    }
    let shader = shaders::hlsl_with(LONG, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("ITER".into(), iterations.to_string())], ..Default::default() });
    let data = device.create_buffer(BufferDesc { size: 64 * 64 * 4, stride: 4, ..Default::default() }).unwrap();
    let c = device.create_compute(&shader, ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
    Some((c, data))
}

/// Devices with breadcrumbs on (fresh: a loss is sticky), debug ones with
/// `COMPUSHADY_TEST_DEBUG=1`.
pub fn breadcrumb_devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::pick_best(Device::discover_with(b, BackendOptions { breadcrumbs: true, debug, ..Default::default() }).ok()?).ok())
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Run a future to completion on this thread (tests: no runtime).
pub fn block_on<F: std::future::Future>(f: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl std::task::Wake for Unpark {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::task::Waker::from(std::sync::Arc::new(Unpark(std::thread::current())));
    let mut cx = std::task::Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

/// dispatch_rays_indirect's ray generation (spec 2026-12-02 §8): every ray writes 1 + its linear
/// index into `cover`; ray (0, 0, 0) writes DispatchRaysDimensions() into `dims`.
pub const COVER_LIBRARY: &str = r#"
RWStructuredBuffer<uint> cover : register(u0);
RWStructuredBuffer<uint> dims : register(u1);

[shader("raygeneration")]
void raygen()
{
    uint3 i = DispatchRaysIndex();
    uint3 n = DispatchRaysDimensions();
    uint index = (i.z * n.y + i.y) * n.x + i.x;
    cover[index] = 1 + index;
    if (i.x == 0 && i.y == 0 && i.z == 0)
    {
        dims[0] = n.x;
        dims[1] = n.y;
        dims[2] = n.z;
    }
}
"#;

/// A compute shader writing `(x, y, z)` at u32 `index` of `args` (a structured buffer of uints,
/// zeros before), after a dependent multiply-add chain of 1 << 18 steps (about 1 ms on one
/// thread, plan Q13). The stored values depend on the chain (`k` is 0 unless the chain lands on
/// one constant), so the compiler keeps it, and a read of `args` that doesn't wait for this
/// write sees zeros: test 1 then fails.
pub fn args_writer(index: u32, [x, y, z]: [u32; 3]) -> String {
    format!(
        "RWStructuredBuffer<uint> args : register(u0);\n\
         [numthreads(1, 1, 1)]\n\
         void main()\n\
         {{\n\
         uint v = args[{index}];\n\
         for (uint i = 0; i < (1u << 18); i++)\n\
         v = v * 1664525u + 1013904223u;\n\
         uint k = v == 0x9e3779b9u ? 0x80000000u : 0u;\n\
         args[{index}] = {x}u ^ k; args[{i1}] = {y}u ^ k; args[{i2}] = {z}u ^ k;\n\
         }}\n",
        i1 = index + 1,
        i2 = index + 2
    )
}

pub fn cover_raytracer(device: &Device, cover: &Buffer, dims: &Buffer) -> RayTracer {
    device.create_raytracer(&shaders::hlsl(COVER_LIBRARY, "", "lib_6_3"), RayTracerDesc { raygen: "raygen", uav: &[cover, dims], ..Default::default() }).unwrap()
}

/// `len` words: `1 + i` for the first `count`, the 0xFFFFFFFF prefill after.
pub fn expected_cover(count: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| if i < count { i + 1 } else { u32::MAX }).collect()
}

/// Devices that run dispatch_rays_indirect (with DXC), or why not.
pub fn rays_indirect_ready(device: &Device) -> bool {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return false;
    }
    if !device.capabilities().raytracing_pipeline {
        println!("skipped: {:?} has no dispatch_rays_indirect", device.backend());
        return false;
    }
    true
}
