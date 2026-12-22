//! Helpers of the tests of buffers and waits across devices.
#![allow(dead_code)]
use compushady::*;

pub const WORDS: u32 = 1 << 16;
pub const A: &str = "RWStructuredBuffer<uint> o : register(u0); [numthreads(64, 1, 1)] void main(uint3 d : SV_DispatchThreadID) { o[d.x] = o[d.x] * 3 + d.x; }";
pub const B: &str = "RWStructuredBuffer<uint> o : register(u0); [numthreads(64, 1, 1)] void main(uint3 d : SV_DispatchThreadID) { uint v = o[d.x]; o[d.x] = (v ^ (v << 7)) + 12345; }";

pub fn after(v: u32, i: u32) -> u32 {
    let v = v.wrapping_mul(3).wrapping_add(i);
    (v ^ (v << 7)).wrapping_add(12345)
}

pub fn discover() -> Vec<Device> {
    if std::env::var("COMPUSHADY_TEST_BACKEND").is_ok_and(|b| b != "vulkan") {
        return Vec::new();
    }
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    let all = Device::discover_with(BackendKind::Vulkan, BackendOptions { debug, ..Default::default() }).unwrap_or_default();
    all.into_iter().filter(|d| d.capabilities().cross_device_buffers).collect()
}

/// (source, consumer): both orders of two hardware GPUs, else two devices of the first.
pub fn pairs() -> Vec<(Device, Device)> {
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

pub fn shared(a: &Device, b: &Device, words: u32) -> (Buffer, Buffer) {
    let mut v = Device::create_cross_device_buffer(&[a, b], &BufferDesc { size: words as u64 * 4, stride: 4, ..Default::default() }).unwrap();
    let second = v.pop().unwrap();
    (v.pop().unwrap(), second)
}

pub fn compute(device: &Device, src: &str, uav: &Resource) -> Compute {
    device.create_compute(&shaders::hlsl(src, "main", "cs_6_0"), ComputeDesc { uav: &[uav], ..Default::default() }).unwrap()
}

pub fn words(b: &Buffer) -> Vec<u32> {
    b.readback(0, 0).unwrap().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

pub fn own(device: &Device, heap_type: HeapType, size: u64) -> Buffer {
    device.create_buffer(BufferDesc { size, heap_type, stride: 4, ..Default::default() }).unwrap()
}

/// `rounds` of A on `a` then B on `b`, each queue waiting for the other's last fence.
pub fn ping_pong(a: &Device, b: &Device, x: &Buffer, y: &Buffer, rounds: u32) -> Fence {
    let (ca, cb) = (compute(a, A, x), compute(b, B, y));
    let (qa, qb) = (a.queue(QueueKind::Main), b.queue(QueueKind::Main));
    let mut last: Option<Fence> = None;
    for _ in 0..rounds {
        if let Some(f) = &last {
            qa.wait(f).unwrap();
        }
        qb.wait(&ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap()).unwrap();
        last = Some(cb.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap());
    }
    last.unwrap()
}

pub fn expected(rounds: u32) -> Vec<u32> {
    (0..WORDS).map(|i| (0..rounds).fold(0, |v, _| after(v, i))).collect()
}
