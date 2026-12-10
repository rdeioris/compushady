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

#[test]
#[ignore = "a 20 second stress test of a driver deadlock"]
fn vulkan_devices_created_while_d3d12_devices_warm_up() {
    let available = BackendKind::available();
    if !available.contains(&BackendKind::Vulkan) || !available.contains(&BackendKind::D3D12) {
        println!("skipped: needs Vulkan and D3D12");
        return;
    }
    let (created, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
    let threads: Vec<_> = (0..2 * THREADS)
        .map(|i| {
            let (created, stop) = (created.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Relaxed) {
                    if i % 2 == 0 {
                        // `capabilities` creates the logical device (vkCreateDevice).
                        let device = Device::best(BackendKind::Vulkan).unwrap();
                        let _ = device.capabilities();
                    } else {
                        // The first command list warms its pair up with a TLAS build.
                        let device = Device::best(BackendKind::D3D12).unwrap();
                        let _ = device.create_command_list().unwrap();
                    }
                    created.fetch_add(1, Relaxed);
                }
            })
        })
        .collect();
    let start = Instant::now();
    let (mut seen, mut moved) = (0, Instant::now());
    while start.elapsed() < RUN {
        std::thread::sleep(Duration::from_millis(250));
        let now = created.load(Relaxed);
        if now != seen {
            (seen, moved) = (now, Instant::now());
        }
        // The stuck threads never return: failing ends the process with them.
        assert!(moved.elapsed() < STALL, "no device created for {STALL:?} after {seen}: the drivers deadlocked");
    }
    stop.store(true, Relaxed);
    // A creation in progress may still deadlock: the joins are watched too.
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
    println!("{} devices created", created.load(Relaxed));
}
