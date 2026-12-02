//! Device loss through the test hook (spec 2026-11-28-timestamps-debugging-design §8 test 6).
mod debug_common;

use compushady::*;
use debug_common::*;

/// The hook's loss. The report is not checked here: `COMPUSHADY_BREADCRUMBS=1` in the
/// environment gives every device one (review M-18).
fn is_hook(e: &Error) -> bool {
    matches!(e, Error::DeviceLost { reason, report: _ } if reason == "test hook")
}

#[test]
fn the_hook_fails_every_later_call() {
    for device in devices() {
        let readback = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let src = device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&src, &readback, &CopyRegion::default()).unwrap();
        let unsubmitted = device.create_command_list().unwrap();
        let fence = device.submit(device.create_command_list().unwrap()).unwrap();
        device.debug_lose("test hook");
        let b = device.backend();
        assert!(device.is_lost(), "{b:?}");
        assert!(is_hook(&fence.wait().unwrap_err()), "{b:?} wait");
        assert!(is_hook(&device.submit(list).unwrap_err()), "{b:?} submit");
        assert!(is_hook(&device.create_buffer(BufferDesc { size: 16, ..Default::default() }).err().unwrap()), "{b:?} creation");
        assert!(is_hook(&device.create_command_list().err().unwrap()), "{b:?} list");
        assert!(is_hook(&readback.readback(0, 0).unwrap_err()), "{b:?} readback");
        assert!(is_hook(&src.copy_to(&readback, &CopyRegion::default()).unwrap_err()), "{b:?} one-shot copy");
        // Dropping objects of a lost device is safe.
        drop((unsubmitted, readback, src, fence));
        println!("{b:?}: lost as expected");
    }
}

/// A wait in progress when the device is lost returns the loss (review M-4): about 200 ms of
/// work, and the hook fires once the waiter has been waiting for 20 ms. The waiter returns
/// whether the work was done when its wait ended: a wait that started after the hook returns
/// at once, before the work is done, so `true` proves it blocked across the loss. A waiter
/// that was late (the loss, but not done) is skipped; an `Ok` still fails.
#[test]
fn a_blocked_wait_returns_the_loss() {
    for device in devices() {
        let Some((c, _data)) = long_compute(&device, 1 << 22) else { continue };
        let mut list = device.create_command_list().unwrap();
        for _ in 0..20 {
            list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        }
        let fence = device.submit(list).unwrap();
        let watched = fence.clone();
        let started = std::sync::Arc::new(std::sync::Barrier::new(2));
        let go = started.clone();
        let waiter = std::thread::spawn(move || {
            go.wait();
            let r = fence.wait();
            (r, fence.is_done())
        });
        started.wait();
        std::thread::sleep(std::time::Duration::from_millis(20));
        if watched.is_done() {
            println!("skipped: {:?}: the work finished before the hook", device.backend());
            waiter.join().unwrap().0.unwrap();
            continue;
        }
        device.debug_lose("test hook");
        let (r, done) = waiter.join().unwrap();
        let b = device.backend();
        assert!(is_hook(&r.unwrap_err()), "{b:?}");
        if !done {
            println!("skipped: {b:?}: the waiter was late (its wait started after the hook)");
            continue;
        }
    }
}

/// Spec §6.1 "GpuFuture completion" (review I-2): awaiting a fence that is already done
/// returns the loss.
#[test]
fn a_future_returns_the_loss() {
    for device in devices() {
        let fence = device.submit(device.create_command_list().unwrap()).unwrap();
        fence.wait().unwrap();
        device.debug_lose("test hook");
        let r = block_on(fence.into_future());
        assert!(is_hook(&r.unwrap_err()), "{:?}", device.backend());
    }
}

#[test]
fn with_breadcrumbs_the_hook_carries_a_report() {
    for device in breadcrumb_devices() {
        let mut list = device.create_command_list().unwrap();
        list.set_label("frame 1");
        list.push_group("frame");
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // Before any loss: on Metal no command buffer failed, so the report has only the table.
        if device.backend() == BackendKind::Metal {
            let now = device.debug_breadcrumb_report().unwrap();
            assert_eq!(now.list, "frame 1", "{now:?}");
            assert!(now.open_groups.is_empty() && now.last_completed.is_none() && now.details.is_empty(), "{now:?}");
        }
        device.debug_lose("test hook");
        let e = device.create_command_list().err().unwrap();
        let Error::DeviceLost { reason, report } = e else { panic!("{e:?}") };
        assert_eq!(reason, "test hook");
        let report = report.unwrap_or_else(|| panic!("{:?}: no report with breadcrumbs", device.backend()));
        println!("{:?} ({}): {report:?}", device.backend(), device.debug_breadcrumb_kind());
        // The hook reaches no breadcrumb: the list comes from compushady's own table (the only
        // list, done, so the last one).
        assert_eq!(report.list, "frame 1", "{:?}", device.backend());
        // Metal reads its encoder statuses from a failed command buffer. Vulkan's depends on the
        // driver: AMD markers first (RADV, and NVIDIA too), checkpoints with
        // COMPUSHADY_VULKAN_NV_CHECKPOINTS=1.
        let kind = device.debug_breadcrumb_kind();
        match device.backend() {
            BackendKind::D3D12 => assert_eq!(kind, "dred"),
            BackendKind::Vulkan => {
                assert!(["amd-buffer-marker", "nv-checkpoints", "none"].contains(&kind), "{kind}");
                // Checkpoints are read only after the driver reports a loss, and the hook is not one.
                assert!(!report.details.is_empty(), "{report:?}");
                if kind == "amd-buffer-marker" {
                    assert_eq!(report.last_completed.as_deref(), Some("frame"), "{report:?}");
                }
            }
            BackendKind::Metal => {
                assert_eq!(kind, "metal-encoder-status");
                // No command buffer failed: no encoder status, no group reached.
                assert!(report.open_groups.is_empty() && report.last_completed.is_none() && report.details.is_empty(), "{report:?}");
            }
            b => assert_eq!(kind, "none", "{b:?}"),
        }
    }
}

/// Metal records the group event numbers at each encoder's open and close, one entry per encoder
/// (review I-4): a carrier encoder of two timestamps has its own entry inside a group, a marker
/// between encoders goes to the next one, and one inside an encoder to its close.
#[test]
fn metal_numbers_every_encoder() {
    for device in breadcrumb_devices() {
        if device.backend() != BackendKind::Metal {
            println!("skipped: {:?} (Metal only)", device.backend());
            continue;
        }
        let Some((c, _data)) = long_compute(&device, 4) else { return };
        let q = device.create_timestamps(4).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.push_group("outer");
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        // Nothing between the two timestamps: a carrier blit takes them.
        list.write_timestamp(&q, 0).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.marker("between");
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.marker("inside");
        list.pop_group().unwrap();
        let n = list.debug_encoder_numbers();
        assert_eq!(n.len(), list.debug_encoder_count(), "{n:?}");
        assert_eq!(n.len(), 3, "{n:?}");
        // Numbers are device-wide: relative to the push.
        let a = n[0].0;
        assert!(a > 0, "{n:?}");
        assert_eq!(n, [(a, a), (a, a), (a + 1, a + 2)]);
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// With VK_AMD_buffer_marker the marker buffer can be read on a live device (Q20): after a list
/// completes, its last event is reached.
#[test]
fn amd_markers_reach_the_last_event() {
    for device in breadcrumb_devices() {
        if device.debug_breadcrumb_kind() != "amd-buffer-marker" {
            println!("skipped: {:?} records {}", device.backend(), device.debug_breadcrumb_kind());
            continue;
        }
        let mut list = device.create_command_list().unwrap();
        list.set_label("markers");
        list.push_group("frame");
        list.push_group("shadows");
        list.pop_group().unwrap();
        list.marker("end of frame");
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let r = device.debug_breadcrumb_report().unwrap();
        assert_eq!(r.list, "markers");
        assert!(r.open_groups.is_empty(), "{r:?}");
        assert_eq!(r.last_completed.as_deref(), Some("frame"), "{r:?}");
        clean(&device);
    }
}

/// The AMD end markers (which catch a reset the driver does not report) never fail a list that
/// ran: also when more lists than the marker slots are in flight, and waited for late.
#[test]
fn amd_end_markers_pass_lists_that_ran() {
    for device in breadcrumb_devices() {
        if device.debug_breadcrumb_kind() != "amd-buffer-marker" {
            println!("skipped: {:?} records {}", device.backend(), device.debug_breadcrumb_kind());
            continue;
        }
        // More than the 256 slots: the first lists' slots are reused before they are waited for.
        let fences: Vec<Fence> = (0..600)
            .map(|i| {
                let mut list = device.create_command_list().unwrap();
                if i % 2 == 0 {
                    list.push_group("frame");
                    list.pop_group().unwrap();
                }
                device.submit(list).unwrap()
            })
            .collect();
        for f in fences.iter().rev() {
            f.wait().unwrap();
        }
        // Waited for at once, while their slots are theirs.
        for _ in 0..4 {
            device.submit(device.create_command_list().unwrap()).unwrap().wait().unwrap();
        }
        assert!(!device.is_lost());
        clean(&device);
    }
}

/// A list held while 256 later lists are created shares its AMD marker slot with the last of
/// them, and runs after it: neither fence may then read as lost (review of Task 8, Important 1).
#[test]
fn amd_end_markers_pass_a_held_list() {
    for device in breadcrumb_devices() {
        if device.debug_breadcrumb_kind() != "amd-buffer-marker" {
            println!("skipped: {:?} records {}", device.backend(), device.debug_breadcrumb_kind());
            continue;
        }
        let mut held = device.create_command_list().unwrap();
        held.push_group("held");
        held.pop_group().unwrap();
        // The 256th of these takes the held list's slot; the others are dropped unsubmitted.
        let mut later: Vec<CommandList> = (0..256).map(|_| device.create_command_list().unwrap()).collect();
        let mut sharing = later.pop().unwrap();
        drop(later);
        sharing.push_group("sharing");
        sharing.pop_group().unwrap();
        let sharing = device.submit(sharing).unwrap();
        sharing.wait().unwrap();
        let held = device.submit(held).unwrap();
        held.wait().unwrap();
        sharing.wait().unwrap();
        assert!(!device.is_lost());
        device.submit(device.create_command_list().unwrap()).unwrap().wait().unwrap();
        clean(&device);
    }
}
