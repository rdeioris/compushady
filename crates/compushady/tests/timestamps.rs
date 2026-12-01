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

fn ticks(device: &Device, rb: &Buffer) -> Vec<u64> {
    let _ = device;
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
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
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
        let t = ticks(&device, &rb);
        let b = device.backend();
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
        let first = ticks(&device, &rb);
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
        let second = ticks(&device, &rb);
        assert!(second[3] > first[1], "{:?}: the rewrite resolves to the newer value: {first:?} then {second:?}", device.backend());
        assert_eq!(second[2], 0);
        let copied: Vec<u64> = words_of(&device, &gpu).chunks(2).map(|w| u64::from_le_bytes([w[0], w[1]].concat().try_into().unwrap())).collect();
        assert_eq!(copied[1], second[3], "the Default buffer got the same value");
        clean(&device);
    }
}

/// The resolve writes its buffer as a copy does: a copy out of it later in the same list gets a
/// barrier and sees the resolved ticks (and the validation layers see no hazard). Timestamps go
/// between debug groups too.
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
        list.copy(&gpu, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let t = ticks(&device, &rb);
        assert!(t[1] != 0 && t[1] < t[2], "{:?}: {t:?}", device.backend());
        assert_eq!(t[3], 0, "{:?}: {t:?}", device.backend());
        clean(&device);
    }
}
