//! Buffers and waits across devices (spec 2026-12-22-cross-device-design). Two GPUs where the
//! machine has them, else two devices of one GPU. COMPUSHADY_CROSS_DEVICE_RELAY=1 runs the same
//! tests through the relay, COMPUSHADY_TEST_DEBUG=1 under the validation layer.
#[path = "debug_common/mod.rs"]
mod debug_common;

use compushady::*;
use debug_common::*;

const WORDS: u32 = 1 << 16;
const A: &str = "RWStructuredBuffer<uint> o : register(u0); [numthreads(64, 1, 1)] void main(uint3 d : SV_DispatchThreadID) { o[d.x] = o[d.x] * 3 + d.x; }";
const B: &str = "RWStructuredBuffer<uint> o : register(u0); [numthreads(64, 1, 1)] void main(uint3 d : SV_DispatchThreadID) { uint v = o[d.x]; o[d.x] = (v ^ (v << 7)) + 12345; }";

fn after(v: u32, i: u32) -> u32 {
    let v = v.wrapping_mul(3).wrapping_add(i);
    (v ^ (v << 7)).wrapping_add(12345)
}

fn discover() -> Vec<Device> {
    if std::env::var("COMPUSHADY_TEST_BACKEND").is_ok_and(|b| b != "vulkan") {
        return Vec::new();
    }
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    let all = Device::discover_with(BackendKind::Vulkan, BackendOptions { debug, ..Default::default() }).unwrap_or_default();
    all.into_iter().filter(|d| d.capabilities().cross_device_buffers).collect()
}

/// (source, consumer): both orders of two hardware GPUs, else two devices of the first.
fn pairs() -> Vec<(Device, Device)> {
    let devices = discover();
    let gpus: Vec<_> = devices.iter().filter(|d| d.info().is_hardware).cloned().collect();
    let pairs = match (&gpus[..], &devices[..]) {
        ([a, b, ..], _) => vec![(a.clone(), b.clone()), (b.clone(), a.clone())],
        (_, [a, ..]) => {
            vec![(a.clone(), discover().swap_remove(0))]
        }
        _ => Vec::new(),
    };
    if pairs.is_empty() {
        println!("skipped: no device with cross-device buffers");
    }
    for (a, b) in &pairs {
        println!("{} -> {}", a.info().name, b.info().name);
    }
    pairs
}

fn shared(a: &Device, b: &Device, words: u32) -> (Buffer, Buffer) {
    let mut v = Device::create_cross_device_buffer(&[a, b], &BufferDesc { size: words as u64 * 4, stride: 4, ..Default::default() }).unwrap();
    let second = v.pop().unwrap();
    (v.pop().unwrap(), second)
}

fn compute(device: &Device, src: &str, uav: &Resource) -> Compute {
    device.create_compute(&shaders::hlsl(src, "main", "cs_6_0"), ComputeDesc { uav: &[uav], ..Default::default() }).unwrap()
}

fn words(b: &Buffer) -> Vec<u32> {
    b.readback(0, 0).unwrap().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn own(device: &Device, heap_type: HeapType, size: u64) -> Buffer {
    device.create_buffer(BufferDesc { size, heap_type, stride: 4, ..Default::default() }).unwrap()
}

#[test]
fn shaders_copies_views_and_the_cpu() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        let init: Vec<u32> = (0..WORDS).map(|i| i * 7).collect();
        x.upload(&bytes(&init), 0).unwrap();
        // Blocking calls: no fence to wait for.
        compute(&a, A, &x).dispatch(WORDS / 64, 1, 1, &[]).unwrap();
        compute(&b, B, &y).dispatch(WORDS / 64, 1, 1, &[]).unwrap();
        let want: Vec<u32> = init.iter().zip(0..).map(|(v, i)| after(*v, i)).collect();
        assert!(words(&x) == want);
        // To VRAM and back into the shared memory at an offset, read by the other device.
        let vram = own(&b, HeapType::Default, WORDS as u64 * 4);
        y.copy_to(&vram, &CopyRegion::default()).unwrap();
        vram.copy_to(&y, &CopyRegion { size: 256, src_offset: 1024, dst_offset: 0, ..Default::default() }).unwrap();
        let rb = own(&a, HeapType::Readback, 256);
        x.copy_to(&rb, &CopyRegion { size: 256, ..Default::default() }).unwrap();
        assert_eq!(words(&rb), want[256..320]);
        // Uniform and typed reads.
        let mut typed = Device::create_cross_device_buffer(&[&a, &b], &BufferDesc { size: 256, format: Some(Format::R32_UINT), ..Default::default() }).unwrap();
        typed[0].upload(&bytes(&(1..65).collect::<Vec<u32>>()), 0).unwrap();
        let out = own(&b, HeapType::Default, 8);
        let src = "cbuffer C : register(b0) { uint4 c; }; Buffer<uint> t : register(t0); RWStructuredBuffer<uint> o : register(u0); [numthreads(1, 1, 1)] void main() { o[0] = c.z; o[1] = t[63]; }";
        let t = typed.pop().unwrap();
        b.create_compute(&shaders::hlsl(src, "main", "cs_6_0"), ComputeDesc { cbv: &[&t], srv: &[&t], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        let rb = own(&b, HeapType::Readback, 8);
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(words(&rb), [3, 64]);
        // The memory outlives the first device's buffer.
        drop(x);
        assert_eq!(y.map().unwrap().len(), WORDS as usize * 4);
        clean(&a);
        clean(&b);
    }
}

#[test]
fn not_a_ray_tracing_input() {
    for (a, b) in pairs() {
        if a.capabilities().raytracing {
            let (x, _y) = shared(&a, &b, 64);
            let geometry = [BlasGeometry::Aabbs { aabbs: &x, offset: 0, stride: 24, count: 1 }];
            assert!(matches!(a.create_blas(&geometry), Err(Error::Unsupported(_))));
        }
    }
}
