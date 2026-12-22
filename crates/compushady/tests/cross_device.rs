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

/// `rounds` of A on `a` then B on `b`, each queue waiting for the other's last fence.
fn ping_pong(a: &Device, b: &Device, x: &Buffer, y: &Buffer, rounds: u32) -> Fence {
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

fn expected(rounds: u32) -> Vec<u32> {
    (0..WORDS).map(|i| (0..rounds).fold(0, |v, _| after(v, i))).collect()
}

#[test]
fn a_thousand_round_trips() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        // Under validation the sheer count only costs time.
        let rounds = if std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1") { 100 } else { 1000 };
        ping_pong(&a, &b, &x, &y, rounds).wait().unwrap();
        assert!(words(&x) == expected(rounds));
        clean(&a);
        clean(&b);
    }
}

#[test]
fn blocking_calls_lists_and_recorded_lists_wait() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        let (ca, cb) = (compute(&a, A, &x), compute(&b, B, &y));
        let q = b.queue(QueueKind::Main);
        let mut list = b.create_reusable_command_list().unwrap();
        list.dispatch(&cb, WORDS / 64, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for round in 0..3 {
            let f = ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
            q.wait(&f).unwrap();
            match round {
                0 => cb.dispatch(WORDS / 64, 1, 1, &[]).unwrap(),
                1 => {
                    let mut list = b.create_command_list().unwrap();
                    list.dispatch(&cb, WORDS / 64, 1, 1, &[]).unwrap();
                    b.submit(list).unwrap().wait().unwrap();
                }
                _ => b.submit_recorded(&recorded).unwrap().wait().unwrap(),
            }
            assert!(words(&y) == expected(round + 1), "round {round}");
            // A finished fence of another device adds nothing and is accepted.
            q.wait(&f).unwrap();
        }
        clean(&a);
        clean(&b);
    }
}

/// A shared fence at 0, signaled on a panic: the unwinding waits for the GPUs' work.
struct Gate(SharedTimeline);

impl Gate {
    fn new(device: &Device) -> Self {
        Self(device.create_shared_fence(0).unwrap())
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.0.signal(1);
        }
    }
}

/// The source queue itself waits for a CPU signal: a SYNC_FD cannot be exported, so this takes
/// the relay; the caller and the destructors must not block meanwhile.
#[test]
fn a_source_that_waits_for_the_cpu() {
    for (a, b) in pairs().into_iter().filter(|(a, _)| a.capabilities().shared_fences) {
        for kind in [QueueKind::Main, QueueKind::Compute] {
            let (x, y) = shared(&a, &b, WORDS);
            let (ca, cb) = (compute(&a, A, &x), compute(&b, B, &y));
            let gate = Gate::new(&a);
            a.queue(kind).wait_shared(&gate.0, 1).unwrap();
            // With `Compute`, the main queue's work waits through the compute queue's.
            let mut list = a.create_command_list_for(kind).unwrap();
            list.dispatch(&ca, WORDS / 64, 1, 1, &[]).unwrap();
            let first = a.queue(kind).submit(list).unwrap();
            a.queue(QueueKind::Main).wait(&first).unwrap();
            let f = ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
            b.queue(QueueKind::Main).wait(&f).unwrap();
            let done = cb.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
            drop(own(&b, HeapType::Default, 64)); // a destructor waits only for earlier work
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!f.is_done() && !done.is_done());
            gate.0.signal(1).unwrap();
            done.wait().unwrap();
            let want: Vec<u32> = (0..WORDS).map(|i| after(i, i)).collect(); // A gives i, then A and B
            assert!(words(&y) == want, "{kind:?}");
            clean(&a);
            clean(&b);
        }
    }
}

#[test]
fn dropped_while_in_use() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        // The buffers' last handles, the fences and the pipelines go while the GPUs work.
        ping_pong(&a, &b, &x, &y, 50);
        drop((x, y));
        clean(&a);
        clean(&b);
        for first in [0, 1] {
            let (x, y) = shared(&a, &b, WORDS);
            let _ = ping_pong(&a, &b, &x, &y, 50);
            let map = if first == 0 { y.map().unwrap() } else { x.map().unwrap() };
            drop((x, y));
            drop(map);
        }
        // Whole devices: opened here, so that these are the last handles.
        let mut fresh = discover();
        let find = |list: &mut Vec<Device>, name: &str| list.iter().position(|d| d.info().name == name).map(|i| list.swap_remove(i));
        for source_first in [true, false] {
            if fresh.len() < 2 {
                fresh = discover();
                fresh.extend(discover());
            }
            let (Some(a), Some(b)) = (find(&mut fresh, &a.info().name), find(&mut fresh, &b.info().name)) else { panic!("the devices are gone") };
            let (x, y) = shared(&a, &b, WORDS);
            let last = ping_pong(&a, &b, &x, &y, 50);
            if source_first {
                drop((x, a));
                last.wait().unwrap();
                assert!(words(&y) == expected(50));
            } else {
                drop((last, y, b));
                a.wait_idle().unwrap();
            }
            fresh.clear();
        }
    }
}

/// Threads that wait in opposite directions: no deadlock (10 s), right results.
#[test]
fn opposite_directions_at_once() {
    for (a, b) in pairs().into_iter().take(1) {
        let (done, finished) = std::sync::mpsc::channel();
        let mut threads = Vec::new();
        for (a, b) in [(a.clone(), b.clone()), (b, a)] {
            let done = done.clone();
            threads.push(std::thread::spawn(move || {
                let (x, y) = shared(&a, &b, WORDS);
                ping_pong(&a, &b, &x, &y, 200).wait().unwrap();
                done.send(words(&y) == expected(200)).unwrap();
            }));
        }
        for _ in 0..2 {
            assert!(finished.recv_timeout(std::time::Duration::from_secs(10)).expect("deadlock or a panic"));
        }
        // They drop the devices: the process must not exit meanwhile.
        threads.into_iter().for_each(|t| t.join().unwrap());
    }
}

/// Fences waited for out of order: the relay has a fence that needs the CPU, then gets an
/// earlier one that does not, and whose waiter must run before the CPU signals.
#[test]
fn an_earlier_fence_after_a_later_one() {
    let _busy = busy_gpu();
    for (a, b) in pairs().into_iter().filter(|(a, _)| a.capabilities().shared_fences) {
        // Another device on `b`'s GPU: on one device a queue may wait for both.
        let c = discover().into_iter().find(|d| d.info().name == b.info().name).unwrap();
        let Some((long, _data)) = long_compute(&a, LONG_50_MS) else { return };
        let gate = Gate::new(&a);
        let early = long.dispatch_submit(64, 1, 1, &[]).unwrap();
        a.queue(QueueKind::Main).wait_shared(&gate.0, 1).unwrap();
        let late = long.dispatch_submit(1, 1, 1, &[]).unwrap();
        c.queue(QueueKind::Main).wait(&late).unwrap();
        b.queue(QueueKind::Main).wait(&early).unwrap();
        let (y, z) = (own(&b, HeapType::Default, WORDS as u64 * 4), own(&c, HeapType::Default, WORDS as u64 * 4));
        let first = compute(&b, B, &y).dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
        let second = compute(&c, B, &z).dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
        let start = std::time::Instant::now();
        while !first.is_done() && start.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let (first_done, others) = (first.is_done(), late.is_done() || second.is_done());
        gate.0.signal(1).unwrap(); // before the assertions: their unwinding waits for the GPUs
        second.wait().unwrap();
        assert!(first_done, "the earlier fence waited for the later one");
        assert!(!others);
        clean(&a);
        clean(&b);
        clean(&c);
    }
}

/// Another copy of the crate has the source's queue wait for the CPU, which this one cannot see.
#[test]
fn a_source_queue_shared_with_another_copy() {
    for (a, b) in pairs().into_iter().filter(|(a, _)| a.capabilities().shared_fences) {
        let other = unsafe { Device::adopt_native(&a.export_native().unwrap()) }.unwrap();
        let (x, y) = shared(&a, &b, WORDS);
        let gate = Gate::new(&other);
        other.queue(QueueKind::Main).wait_shared(&gate.0, 1).unwrap();
        let f = compute(&a, A, &x).dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
        b.queue(QueueKind::Main).wait(&f).unwrap();
        let done = compute(&b, B, &y).dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
        gate.0.signal(1).unwrap();
        done.wait().unwrap();
        assert!(words(&y) == expected(1));
        clean(&a);
        clean(&b);
    }
}

/// A thread that waits for a busy queue of one device must not hold up another device's wait
/// for the same source, on which the CPU signal that frees that queue may depend.
#[test]
fn a_busy_waiting_queue_holds_up_no_other_device() {
    for (a, b) in pairs().into_iter().filter(|(a, b)| a.capabilities().shared_fences && b.capabilities().async_compute) {
        let c = discover().into_iter().find(|d| d.info().name == b.info().name).unwrap();
        let (x, y) = (own(&a, HeapType::Default, WORDS as u64 * 4), own(&b, HeapType::Default, WORDS as u64 * 4));
        let dropped = own(&b, HeapType::Default, 64);
        let (ca, cb) = (compute(&a, A, &x), compute(&b, B, &y));
        let gate = Gate::new(&a);
        a.queue(QueueKind::Main).wait_shared(&gate.0, 1).unwrap();
        let f = ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
        b.queue(QueueKind::Main).wait(&f).unwrap();
        cb.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
        // The compute queue waits for the main one, which waits for the gate.
        let mut list = b.create_command_list_for(QueueKind::Compute).unwrap();
        list.dispatch(&cb, WORDS / 64, 1, 1, &[]).unwrap();
        b.submit(list).unwrap();
        let pause = || std::thread::sleep(std::time::Duration::from_millis(100));
        let (done, finished) = std::sync::mpsc::channel();
        let in_time = std::thread::scope(|s| {
            s.spawn(move || drop(dropped)); // holds the compute queue until it is idle
            pause();
            s.spawn(|| b.queue(QueueKind::Compute).wait(&f).unwrap());
            pause();
            s.spawn(|| done.send(c.queue(QueueKind::Main).wait(&f)).unwrap());
            let in_time = finished.recv_timeout(std::time::Duration::from_secs(10));
            gate.0.signal(1).unwrap();
            in_time
        });
        in_time.expect("the other device's wait was held up").unwrap();
        for d in [&a, &b, &c] {
            d.wait_idle().unwrap();
            clean(d);
        }
    }
}

/// An adopted device, waiting (`source` false) or waited for, dropped with a wait pending: once
/// the drop returns nothing uses the native device any more, so its owner may destroy it.
#[test]
fn an_adopted_device_dropped_before_its_owner() {
    for (a, b) in pairs().into_iter().filter(|(a, b)| a.capabilities().shared_fences && b.capabilities().shared_fences) {
        for source in [true, false] {
            // The adopted device's owner, opened here so that this is its last handle.
            let owner = discover().into_iter().find(|d| d.info().name == a.info().name).unwrap();
            let adopted = unsafe { Device::adopt_native(&owner.export_native().unwrap()) }.unwrap();
            let gate = Gate::new(if source { &owner } else { &b });
            let opened = std::sync::atomic::AtomicBool::new(false);
            // The owner's wait: the adopted device's work follows it on their queue.
            let (from, to) = if source { (&adopted, &b) } else { (&b, &adopted) };
            (if source { &owner } else { &b }).queue(QueueKind::Main).wait_shared(&gate.0, 1).unwrap();
            // An empty list: nothing for the device's drop to wait for but the relay.
            let f = from.submit(from.create_command_list().unwrap()).unwrap();
            to.queue(QueueKind::Main).wait(&f).unwrap();
            drop(f);
            std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    opened.store(true, std::sync::atomic::Ordering::SeqCst);
                    gate.0.signal(1).unwrap();
                });
                drop(adopted);
                assert!(opened.load(std::sync::atomic::Ordering::SeqCst), "the drop left the relay with the device (source: {source})");
            });
            drop(gate);
            drop(owner);
            b.wait_idle().unwrap();
            clean(&b);
        }
    }
}

/// Dropping a device that waits for another does not wait for the CPU signal the other needs:
/// the same thread may give it afterwards.
#[test]
fn a_waiting_device_dropped_before_the_signal() {
    for (a, b) in pairs().into_iter().filter(|(a, _)| a.capabilities().shared_fences) {
        // Opened here, so that this is its last handle.
        let waiting = discover().into_iter().find(|d| d.info().name == b.info().name).unwrap();
        let gate = Gate::new(&a);
        a.queue(QueueKind::Main).wait_shared(&gate.0, 1).unwrap();
        let f = a.submit(a.create_command_list().unwrap()).unwrap();
        waiting.queue(QueueKind::Main).wait(&f).unwrap();
        let (done, finished) = std::sync::mpsc::channel();
        let dropping = std::thread::spawn(move || {
            drop(waiting);
            done.send(()).unwrap();
        });
        let in_time = finished.recv_timeout(std::time::Duration::from_secs(10));
        gate.0.signal(1).unwrap();
        dropping.join().unwrap();
        in_time.expect("the drop waited for the CPU signal");
        a.wait_idle().unwrap();
        clean(&a);
    }
}
