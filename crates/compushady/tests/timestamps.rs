//! Timestamps (spec 2026-11-28-timestamps-debugging-design §3, §8 tests 1 and 3).
mod debug_common;

use compushady::*;
use debug_common::*;

/// Devices with timestamps; says why others are skipped.
fn ts_devices() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            // MoltenVK's timestamps are not GPU times: portability devices report none.
            if d.debug_portability() {
                assert!(!d.capabilities().timestamps, "{:?} is a portability device", d.backend());
            }
            if !d.capabilities().timestamps {
                assert!(matches!(d.create_timestamps(2), Err(Error::Unsupported(_))));
                println!("skipped: {:?} has no timestamps", d.backend());
            }
            d.capabilities().timestamps
        })
        .collect()
}

fn ticks(rb: &Buffer) -> Vec<u64> {
    rb.readback(0, 0).unwrap().chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn timestamps_measure_a_long_dispatch_and_an_empty_pass() {
    for device in ts_devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 20) else { return };
        let period = device.timestamp_period_ns();
        assert!(period > 0.0, "{:?} period {period}", device.backend());
        let q = device.create_timestamps(6).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 48, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        if device.capabilities().rasterizer {
            let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
            list.write_timestamp(&q, 2).unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            assert!(matches!(list.write_timestamp(&q, 4), Err(Error::Value(_))), "inside a pass");
            assert!(matches!(list.resolve_timestamps(&q, 0..2, &rb, 0), Err(Error::Value(_))), "inside a pass");
            list.end_render().unwrap();
            list.write_timestamp(&q, 3).unwrap();
        } else {
            list.write_timestamp(&q, 2).unwrap();
            list.write_timestamp(&q, 3).unwrap();
        }
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.resolve_timestamps(&q, 0..6, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let t = ticks(&rb);
        let b = device.backend();
        // In list order, also across the pass, which shares no resource with the dispatches
        // (Metal would overlap them without its fence chain).
        assert!(t[0] < t[1] && t[1] <= t[2] && t[2] <= t[3], "{b:?} not increasing: {t:?}");
        // Generous bounds: about 2 ms on a desktop GPU; a loaded or slow GPU stays far below 1 s.
        let long_ms = (t[1] - t[0]) as f64 * period / 1e6;
        assert!((0.5..1000.0).contains(&long_ms), "{b:?} long dispatch took {long_ms} ms");
        assert!(t[3] - t[2] < t[1] - t[0], "{b:?} the empty pair is not shorter: {t:?}");
        assert_eq!(&t[4..], &[0, 0], "{b:?} never written");
        println!("{b:?}: long dispatch {long_ms:.3} ms, empty pass {:.3} ms", (t[3] - t[2]) as f64 * period / 1e6);
        clean(&device);
    }
}

#[test]
fn resolve_rules() {
    for device in ts_devices() {
        assert!(matches!(device.create_timestamps(0), Err(Error::Value(_))), "no slots");
        let q = device.create_timestamps(4).unwrap();
        assert_eq!(q.count(), 4);
        let rb = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        // Validation.
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.write_timestamp(&q, 4), Err(Error::Value(_))));
        assert!(matches!(list.resolve_timestamps(&q, 0..5, &rb, 0), Err(Error::Value(_))));
        assert!(matches!(list.resolve_timestamps(&q, 0..2, &rb, 4), Err(Error::Value(_))));
        assert!(matches!(list.resolve_timestamps(&q, 0..4, &rb, 40), Err(Error::Value(_))));
        let upload = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        assert!(matches!(list.resolve_timestamps(&q, 0..2, &upload, 0), Err(Error::Value(_))), "Upload destinations are refused (Q21)");
        let texture = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        assert!(matches!(list.resolve_timestamps(&q, 0..2, &texture, 0), Err(Error::Value(_))), "textures are refused");
        // A slot written in a first list, written again in a second: the newer value.
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 0..4, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let first = ticks(&rb);
        assert_eq!((first[0], first[2], first[3]), (0, 0, 0), "never written: {first:?}");
        assert_ne!(first[1], 0);
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 1..2, &gpu, 8).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // A later list resolves the slot the earlier one wrote (into a Default buffer, copied back).
        let mut list = device.create_command_list().unwrap();
        list.resolve_timestamps(&q, 0..2, &rb, 16).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let second = ticks(&rb);
        assert!(second[3] > first[1], "{:?}: the rewrite resolves to the newer value: {first:?} then {second:?}", device.backend());
        assert_eq!(second[2], 0);
        let copied: Vec<u64> = words_of(&device, &gpu).chunks(2).map(|w| u64::from_le_bytes([w[0], w[1]].concat().try_into().unwrap())).collect();
        assert_eq!(copied[1], second[3], "the Default buffer got the same value");
        clean(&device);
    }
}

/// The resolve writes its buffer as a copy does: a copy out of it later in the same list gets a
/// barrier and sees the resolved ticks (and the validation layers see no hazard). On Metal,
/// which writes it when the list completes, the copy goes in a later list. Timestamps go between
/// debug groups too.
#[test]
fn a_resolve_is_ordered_before_later_reads_of_its_buffer() {
    for device in ts_devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 12) else { return };
        let q = device.create_timestamps(3).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 32, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.push_group("timed");
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.pop_group().unwrap();
        list.write_timestamp(&q, 1).unwrap();
        // Slot 2 is never written: its zeros are written as the resolve's other bytes are.
        list.resolve_timestamps(&q, 0..3, &gpu, 8).unwrap();
        if device.backend() == BackendKind::Metal {
            device.submit(list).unwrap().wait().unwrap();
            gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        } else {
            list.copy(&gpu, &rb, &CopyRegion::default()).unwrap();
            device.submit(list).unwrap().wait().unwrap();
        }
        let t = ticks(&rb);
        assert!(t[1] != 0 && t[1] < t[2], "{:?}: {t:?}", device.backend());
        assert_eq!(t[3], 0, "{:?}: {t:?}", device.backend());
        clean(&device);
    }
}

/// Metal writes a resolve's destination when the list completes: any later use of it in the same
/// list is a validation error that leaves the list usable. Other backends allow it.
#[test]
fn a_resolve_destination_is_refused_later_in_its_list_on_metal() {
    for device in ts_devices() {
        let q = device.create_timestamps(2).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 16, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 0..2, &gpu, 0).unwrap();
        let copied = list.copy(&gpu, &rb, &CopyRegion::default());
        let again = list.resolve_timestamps(&q, 0..2, &gpu, 0);
        if device.backend() == BackendKind::Metal {
            assert!(matches!(copied, Err(Error::Value(_))), "a copy out of the destination");
            assert!(matches!(again, Err(Error::Value(_))), "a second resolve into it");
            // The two pass sites: a draw binding it, and it as the index buffer.
            if shaders::dxc::available() {
                let vs = shaders::hlsl(DRAW, "vs", "vs_6_0");
                let ps = shaders::hlsl(DRAW, "ps", "ps_6_0");
                let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], srv: &[&gpu], ..Default::default() }).unwrap();
                let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
                list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
                assert!(matches!(list.draw(&r, 3, 1, 0, 0, &[]), Err(Error::Value(_))), "a draw binding the destination");
                assert!(matches!(list.set_index_buffer(&gpu, 0, IndexFormat::U32), Err(Error::Value(_))), "the destination as index buffer");
                list.end_render().unwrap();
            } else {
                println!("skipped: the pass sites need DXC");
            }
        } else {
            copied.unwrap();
            again.unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        let t = ticks(&rb);
        assert!(t[0] != 0 && t[0] <= t[1], "{:?}: {t:?}", device.backend());
        clean(&device);
    }
}

/// A draw reading a structured buffer (the refusal test's pass sites).
const DRAW: &str = r#"
StructuredBuffer<float4> verts : register(t0);
float4 vs(uint id : SV_VertexID) : SV_Position { return verts[id]; }
float4 ps() : SV_Target0 { return 1; }
"#;

/// Fire and forget: the fence and everything the list uses are dropped while it runs. The
/// objects stay until the work completes (D3D12 ERROR 921 "referenced by GPU operations
/// in-flight", then a process abort, when they went with the fence).
#[test]
fn a_dropped_fence_keeps_what_its_list_uses() {
    for device in ts_devices() {
        let Some((c, data)) = long_compute(&device, 1 << 16) else { return };
        let q = device.create_timestamps(2).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 0..2, &rb, 0).unwrap();
        drop(device.submit(list).unwrap());
        drop((q, rb, c, data));
        // Later submissions free them once the work is done.
        for _ in 0..2 {
            device.submit(device.create_command_list().unwrap()).unwrap().wait().unwrap();
        }
        clean(&device);
    }
}

/// A slot written twice in one list: a later list resolves the second write (review I-2).
#[test]
fn a_later_list_resolves_the_last_write_of_a_slot() {
    for device in ts_devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 16) else { return };
        let q = device.create_timestamps(1).unwrap();
        let in_list = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let later = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.resolve_timestamps(&q, 0..1, &in_list, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let mut list = device.create_command_list().unwrap();
        list.resolve_timestamps(&q, 0..1, &later, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let (second, resolved) = (ticks(&in_list)[0], ticks(&later)[0]);
        assert!(second != 0 && resolved == second, "{:?}: the second write {second}, resolved later {resolved}", device.backend());
        clean(&device);
    }
}

/// Many lists with timestamps recorded before any is submitted, then in flight together: more
/// than Metal's 32 counter sample buffers (review I-3), so its lists share the device's pool.
#[test]
fn many_timestamped_lists_in_flight() {
    const LISTS: u32 = 40;
    for device in ts_devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 10) else { return };
        let q = device.create_timestamps(2 * LISTS).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16 * LISTS as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let lists: Vec<CommandList> = (0..LISTS)
            .map(|i| {
                let mut list = device.create_command_list().unwrap();
                list.write_timestamp(&q, 2 * i).unwrap();
                list.dispatch(&c, 64, 1, 1, &[]).unwrap();
                list.write_timestamp(&q, 2 * i + 1).unwrap();
                list.resolve_timestamps(&q, 2 * i..2 * i + 2, &rb, 16 * i as u64).unwrap();
                list
            })
            .collect();
        let fences: Vec<Fence> = lists.into_iter().map(|l| device.submit(l).unwrap()).collect();
        for f in fences {
            f.wait().unwrap();
        }
        let t = ticks(&rb);
        for pair in t.chunks(2) {
            assert!(pair[0] != 0 && pair[0] < pair[1], "{:?}: {t:?}", device.backend());
        }
        clean(&device);
    }
}

/// More timestamped lists recorded before any submit than Metal's default queue holds (64
/// command buffers), then all submitted from one thread: no submit may block on the queue while
/// it holds the device lock. On a thread with a deadline, so a hang fails the test.
#[test]
fn more_timestamped_lists_than_a_default_metal_queue_holds() {
    const LISTS: u32 = 100;
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for device in ts_devices() {
            let q = device.create_timestamps(2 * LISTS).unwrap();
            let rb = device.create_buffer(BufferDesc { size: 16 * LISTS as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            let lists: Vec<CommandList> = (0..LISTS)
                .map(|i| {
                    let mut list = device.create_command_list().unwrap();
                    list.write_timestamp(&q, 2 * i).unwrap();
                    list.write_timestamp(&q, 2 * i + 1).unwrap();
                    list.resolve_timestamps(&q, 2 * i..2 * i + 2, &rb, 16 * i as u64).unwrap();
                    list
                })
                .collect();
            let fences: Vec<Fence> = lists.into_iter().map(|l| device.submit(l).unwrap()).collect();
            for f in fences {
                f.wait().unwrap();
            }
            let t = ticks(&rb);
            assert!(t.chunks(2).all(|p| p[0] != 0 && p[0] <= p[1]), "{:?}: {t:?}", device.backend());
            clean(&device);
        }
        done.send(()).unwrap();
    });
    match finished.recv_timeout(std::time::Duration::from_secs(120)) {
        Ok(()) => {}
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("recording and submitting {LISTS} timestamped lists did not finish in 120 s"),
        // The thread panicked: its assertion is in the output above.
        Err(e) => panic!("the test thread failed: {e}"),
    }
}

/// Metal's sample pool is finite: once a list holds all of it, `write_timestamp` is an
/// `Error::Value` that leaves the list usable, and the pool is whole again once it completed.
/// (One list: a Metal queue blocks past 64 command buffers, so held lists cannot exhaust it.)
#[test]
fn an_exhausted_metal_sample_pool_refuses_a_timestamp() {
    for device in ts_devices() {
        if device.backend() != BackendKind::Metal {
            println!("skipped: {:?} (Metal only)", device.backend());
            continue;
        }
        let Some((c, _data)) = long_compute(&device, 4) else { return };
        let q = device.create_timestamps(1).unwrap();
        let mut list = device.create_command_list().unwrap();
        // Every timestamp after a dispatch takes that encoder's end sample.
        let mut written = 0;
        let e = loop {
            assert!(written < 1 << 16, "the pool never ran out");
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
            match list.write_timestamp(&q, 0) {
                Ok(()) => written += 1,
                Err(e) => break e,
            }
        };
        assert!(matches!(e, Error::Value(_)), "{e:?}");
        println!("Metal: the sample pool ran out after {written} timestamps in one list");
        device.submit(list).unwrap().wait().unwrap();
        // The pool comes back from a completed handler, which may run just after the wait.
        let mut list = device.create_command_list().unwrap();
        let start = std::time::Instant::now();
        while list.write_timestamp(&q, 0).is_err() {
            assert!(start.elapsed() < std::time::Duration::from_secs(2), "the pool did not come back");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// A list with timestamps reports a loss from its own wait (review I-1: on Metal its fence is
/// the trailing command buffer, which must not hide the list's own).
#[test]
fn a_timestamped_list_reports_a_loss() {
    for device in ts_devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 10) else { return };
        let q = device.create_timestamps(2).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 0..2, &rb, 0).unwrap();
        let fence = device.submit(list).unwrap();
        // The work finishes first: a lost device's objects are dropped with nothing in flight
        // (the D3D12 debug layer aborts on a query heap released while in use).
        let start = std::time::Instant::now();
        while !fence.is_done() {
            assert!(start.elapsed() < std::time::Duration::from_secs(10), "the list never finished");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        device.debug_lose("test hook");
        let b = device.backend();
        assert!(matches!(fence.wait(), Err(Error::DeviceLost { reason, .. }) if reason == "test hook"), "{b:?}");
        assert!(device.is_lost(), "{b:?}");
    }
}

/// Spec §8 test 2: where timestamps fall on Apple silicon's encoder boundaries.
#[test]
fn metal_encoder_boundaries() {
    for device in devices() {
        if device.backend() != BackendKind::Metal {
            println!("skipped: {:?} (Metal only)", device.backend());
            continue;
        }
        // The M2 Pro samples at stage boundaries: a Metal device without timestamps is a failure here.
        assert!(device.capabilities().timestamps, "Metal reports no timestamps");
        let Some((c, _data)) = long_compute(&device, 4) else { return };
        let q = device.create_timestamps(6).unwrap();
        // Two dispatches with a timestamp between them: two encoders.
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        assert_eq!(list.debug_encoder_count(), 2);
        device.submit(list).unwrap().wait().unwrap();
        // A list of timestamps only: one blit encoder.
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        assert_eq!(list.debug_encoder_count(), 1);
        device.submit(list).unwrap().wait().unwrap();
        // A timestamp at the start of a list rides on the first encoder's start: no extra encoder.
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 2).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 3).unwrap();
        assert_eq!(list.debug_encoder_count(), 1);
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        list.resolve_timestamps(&q, 2..4, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let t = ticks(&rb);
        assert!(t.iter().all(|v| *v != 0 && *v != u64::MAX) && t[0] < t[1], "{t:?}");
        // A timestamp after an encoder that something else closed (here a group boundary, Q6)
        // takes that encoder's end (review I-5): two encoders, and the slot lies between the
        // first dispatch's start and the second one's end.
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.push_group("closes the encoder");
        list.write_timestamp(&q, 1).unwrap();
        list.pop_group().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 2).unwrap();
        assert_eq!(list.debug_encoder_count(), 2);
        let rb = device.create_buffer(BufferDesc { size: 24, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        list.resolve_timestamps(&q, 0..3, &rb, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let t = ticks(&rb);
        assert!(t.iter().all(|v| *v != 0 && *v != u64::MAX), "{t:?}");
        assert!(t[0] < t[1] && t[1] <= t[2], "{t:?}");
        clean(&device);
    }
}
