//! A real device loss (spec 2026-11-28-timestamps-debugging-design §8 test 7). `#[ignore]`d: it
//! hangs the GPU until the OS resets it.
//!
//! Run it only on the Linux test box, never on Windows or the Mac (the user's ruling of
//! 2026-12-01; there is no GPU slot lock any more), one test at a time:
//!
//! ```text
//! lspci -k | grep -A3 -iE "vga|3d"; journalctl -k | tail -50   # the GPU before
//! COMPUSHADY_TEST_BACKEND=vulkan timeout 600 cargo test -j 8 -p compushady --test device_lost_real -- --ignored a_hung_dispatch_reports_its_groups --test-threads=1 --nocapture
//! lspci -k | grep -A3 -iE "vga|3d"; journalctl -k | tail -50   # the GPU after: note a reset
//! ```
//!
//! Where the loss shows depends on the driver. amdgpu (Linux 7.0 on the test box) resets only
//! the hung queue: RADV's wait for the hung list returns success, and only the next submission
//! fails, with VK_ERROR_DEVICE_LOST (the context is guilty). With VK_AMD_buffer_marker,
//! compushady sees the hung list's end marker missing and fails that wait already. So the test
//! accepts the loss from the wait or from one follow-up submission: in both cases the report
//! names the hung list, which the table of the last 64 lists still holds.
//!
//! Expected on Vulkan: with AMD or NV markers, `open_groups == ["frame", "shadows", "cascade 2"]`
//! and `list == "hang test"`; without them, empty groups and a `details` that says so. The D3D12
//! and Metal arms below document what those backends report; they are covered by the hook tests
//! and the pure unit tests of DRED's replay and Metal's `reached`.
mod debug_common;

use compushady::*;
use debug_common::*;

/// Spins until a value the CPU never changes: never ends.
const HANG: &str = r#"
globallycoherent RWStructuredBuffer<uint> flag : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    uint spins = 0;
    while (flag[0] == 0)
    {
        spins++;
        flag[1] = spins;
    }
}
"#;

#[test]
#[ignore]
fn a_hung_dispatch_reports_its_groups() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in breadcrumb_devices() {
        let b = device.backend();
        let flag = gpu_buffer(&device, &[0u8; 8], 4);
        let hang = device.create_compute(&shaders::hlsl(HANG, "main", "cs_6_0"), ComputeDesc { uav: &[&flag], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_label("hang test");
        list.push_group("frame");
        list.push_group("shadows");
        list.push_group("cascade 2");
        list.dispatch(&hang, 1, 1, 1, &[]).unwrap();
        list.pop_group().unwrap();
        list.pop_group().unwrap();
        list.pop_group().unwrap();
        let fence = device.submit(list).unwrap();
        let start = std::time::Instant::now();
        let waited = fence.wait();
        println!("{b:?}: the hung list's wait returned after {:?}: {waited:?}", start.elapsed());
        let from_wait = waited.is_err();
        let e = match waited {
            Err(e) => e,
            Ok(()) => {
                // The loss went unseen: one more submission (a list without groups, so that it
                // adds no reached number) may surface it.
                println!("{b:?}: not lost after the wait; breadcrumbs now: {:#?}", device.debug_breadcrumb_report());
                let next = device.create_command_list().and_then(|mut l| {
                    l.set_label("follow-up");
                    device.submit(l)
                });
                let r = next.and_then(|f| f.wait());
                println!("{b:?}: the follow-up returned {r:?}");
                r.err().unwrap_or_else(|| panic!("{b:?}: the hang was not reported (the wait and a follow-up submission succeeded)"))
            }
        };
        let Error::DeviceLost { reason, report } = e else { panic!("{b:?}: {e:?}") };
        // Used and freed after the loss: errors, not crashes (the Vulkan validation layer crashed
        // in queue calls made after it).
        assert!(hang.dispatch(1, 1, 1, &[]).is_err(), "{b:?}: a dispatch on the lost device");
        drop(flag);
        let report = report.expect("breadcrumbs are on");
        println!("{b:?} ({}): {reason}\n{report:#?}", device.debug_breadcrumb_kind());
        assert!(device.is_lost());
        let groups = ["frame", "shadows", "cascade 2"];
        match (b, device.debug_breadcrumb_kind()) {
            (BackendKind::D3D12, _) => {
                assert_eq!(report.open_groups, groups);
                assert_eq!(report.list, "hang test");
                assert!(report.details.starts_with("DRED"), "{}", report.details);
            }
            (BackendKind::Vulkan, "none") => assert!(report.open_groups.is_empty() && !report.details.is_empty()),
            (BackendKind::Vulkan, kind) => {
                // The end marker catches the reset at the hung list's own wait; RADV alone
                // reports it only at the follow-up submission (review of Task 8, Minor 1).
                if kind == "amd-buffer-marker" {
                    assert!(from_wait, "the loss came from the follow-up submission, not the hung list's wait");
                }
                assert_eq!(report.open_groups, groups);
                assert_eq!(report.list, "hang test");
                assert!(!report.details.is_empty());
            }
            (BackendKind::Metal, _) => {
                assert_eq!(report.open_groups, groups);
                assert_eq!(report.list, "hang test");
            }
            _ => {}
        }
    }
}
