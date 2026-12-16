//! Stress test of a deadlock between NVIDIA's Vulkan and D3D12 drivers (610.88, RTX 3070): a
//! `vkCreateDevice` on one thread against a D3D12 device's first ray tracing call on another
//! (`GetRaytracingAccelerationStructurePrebuildInfo`, which the first command list's warm-up
//! made). Each driver holds its lock and waits for the other's. The D3D12 backend now makes that
//! call at device creation, under the driver lock Vulkan device creation holds too.
//!
//! Ignored: it runs for 20 seconds and only means something on a machine with both backends on
//! one such GPU. Before the fix about 6 runs in 10 deadlocked here:
//! `cargo test -p compushady --test driver_deadlock -- --ignored`
use compushady::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Threads per backend: the test binaries that hung ran eight tests at once.
const THREADS: usize = 4;
const RUN: Duration = Duration::from_secs(20);
/// No device created on any thread for this long is a deadlock (a creation takes under 2 s).
const STALL: Duration = Duration::from_secs(25);

/// Run `round(thread index)` on `2 * THREADS` threads for [`RUN`], and fail when none of them
/// finishes one for [`STALL`].
fn stress(round: impl Fn(usize) + Send + Sync + 'static) {
    let round = Arc::new(round);
    let (finished, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
    let threads: Vec<_> = (0..2 * THREADS)
        .map(|i| {
            let (round, finished, stop) = (round.clone(), finished.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Relaxed) {
                    round(i);
                    finished.fetch_add(1, Relaxed);
                }
            })
        })
        .collect();
    let start = Instant::now();
    let (mut seen, mut moved) = (0, Instant::now());
    while start.elapsed() < RUN {
        std::thread::sleep(Duration::from_millis(250));
        let now = finished.load(Relaxed);
        if now != seen {
            (seen, moved) = (now, Instant::now());
        }
        // The stuck threads never return: failing ends the process with them.
        assert!(moved.elapsed() < STALL, "nothing finished for {STALL:?} after {seen} rounds: the drivers deadlocked");
    }
    stop.store(true, Relaxed);
    // A round in progress may still deadlock: the joins are watched too.
    let joined = Arc::new(AtomicBool::new(false));
    let done = joined.clone();
    let joiner = std::thread::spawn(move || {
        threads.into_iter().for_each(|t| t.join().unwrap());
        done.store(true, Relaxed);
    });
    let end = Instant::now();
    while !joined.load(Relaxed) {
        assert!(end.elapsed() < STALL, "the threads did not finish: the drivers deadlocked");
        std::thread::sleep(Duration::from_millis(50));
    }
    joiner.join().unwrap();
    println!("{} rounds", finished.load(Relaxed));
}

fn has(backends: &[BackendKind]) -> bool {
    let available = BackendKind::available();
    let all = backends.iter().all(|b| available.contains(b));
    if !all {
        println!("skipped: needs {backends:?}");
    }
    all
}

#[test]
#[ignore = "a 20 second stress test of a driver deadlock"]
fn vulkan_devices_created_while_d3d12_devices_warm_up() {
    if !has(&[BackendKind::Vulkan, BackendKind::D3D12]) {
        return;
    }
    stress(|i| {
        if i % 2 == 0 {
            // `capabilities` creates the logical device (vkCreateDevice).
            let device = Device::best(BackendKind::Vulkan).unwrap();
            let _ = device.capabilities();
        } else {
            // The first command list warms its pair up with a TLAS build.
            let device = Device::best(BackendKind::D3D12).unwrap();
            let _ = device.create_command_list().unwrap();
        }
    });
}

/// NVIDIA's D3D12 driver deadlocks with itself (621.47): a D3D12 device released on one thread
/// (here the adapters wgpu's discovery makes a device for) while another creates a pipeline.
#[test]
#[ignore = "a 20 second stress test of a driver deadlock"]
fn d3d12_devices_released_while_pipelines_are_created() {
    if !has(&[BackendKind::Wgpu, BackendKind::D3D12]) {
        return;
    }
    let next = AtomicU64::new(std::process::id() as u64 * 10_000);
    stress(move |i| {
        if i % 2 == 0 {
            let _ = Device::best(BackendKind::Wgpu).unwrap();
        } else {
            let device = Device::best(BackendKind::D3D12).unwrap();
            let out = device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
            for _ in 0..4 {
                // Another shader each time, or the driver's cache answers.
                let n = next.fetch_add(1, Relaxed) as u32;
                let code = format!("RWByteAddressBuffer o : register(u0);\n[numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {{ uint v = t.x; [loop] for (uint i = 0; i < 64; i++) v = v * {n}u + i; o.Store(t.x * 4, v); }}");
                device.create_compute(&shaders::hlsl(&code, "main", "cs_6_0"), ComputeDesc { uav: &[&out], ..Default::default() }).unwrap();
            }
        }
    });
}
