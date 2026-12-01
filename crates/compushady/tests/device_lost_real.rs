//! A real device loss (spec 2026-11-28-timestamps-debugging-design §8 test 7). `#[ignore]`d: it
//! hangs the GPU until the OS resets it.
//!
//! Run it only on the Linux test box, never on Windows or the Mac (the user's ruling of
//! 2026-12-01; there is no GPU slot lock any more), one test at a time:
//!
//! ```text
//! lspci -k | grep -A3 -iE "vga|3d"; dmesg | tail -50        # the GPU before
//! COMPUSHADY_TEST_BACKEND=vulkan timeout 600 cargo test -j 8 -p compushady --test device_lost_real -- --ignored a_hung_dispatch_reports_its_groups --test-threads=1 --nocapture
//! lspci -k | grep -A3 -iE "vga|3d"; dmesg | tail -50        # the GPU after: note a reset
//! ```
//!
//! Expected on Vulkan: with AMD or NV markers, `open_groups == ["frame", "shadows", "cascade 2"]`
//! and `list == "hang test"`; without them, empty groups and a `details` that says so. The D3D12
//! and Metal arms below document what those backends report; they are covered by the hook tests
//! and the pure unit tests of DRED's replay and Metal's `reached`.
mod debug_common;

use compushady::*;
use debug_common::*;

/// Spins until a value the CPU never changes: never ends. The loop counts with an atomic, which
/// compilers cannot remove (a plain loop finished at once on the Linux AMD box).
const HANG: &str = r#"
globallycoherent RWStructuredBuffer<uint> flag : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    uint seen = 0;
    while (seen == 0)
    {
        InterlockedAdd(flag[1], 1);
        InterlockedOr(flag[0], 0, seen);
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
        let e = device.submit(list).and_then(|f| f.wait()).unwrap_err();
        let Error::DeviceLost { reason, report } = e else { panic!("{:?}: {e:?}", device.backend()) };
        let report = report.expect("breadcrumbs are on");
        println!("{:?} ({}): {reason}\n{report:#?}", device.backend(), device.debug_breadcrumb_kind());
        assert!(device.is_lost());
        let groups = ["frame", "shadows", "cascade 2"];
        match (device.backend(), device.debug_breadcrumb_kind()) {
            (BackendKind::D3D12, _) => {
                assert_eq!(report.open_groups, groups);
                assert_eq!(report.list, "hang test");
                assert!(report.details.starts_with("DRED"), "{}", report.details);
            }
            (BackendKind::Vulkan, "none") => assert!(report.open_groups.is_empty() && !report.details.is_empty()),
            (BackendKind::Vulkan, _) | (BackendKind::Metal, _) => {
                assert_eq!(report.open_groups, groups);
                assert_eq!(report.list, "hang test");
            }
            _ => {}
        }
    }
}
