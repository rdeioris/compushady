//! compushady may add an option to RADV_PERFTEST while it creates the Vulkan instance: the
//! program's own value is back afterwards. Alone in its file: it changes the environment.
#![cfg(target_os = "linux")]

use compushady::{BackendKind, Device};

#[test]
fn the_variable_is_put_back() {
    // SAFETY: the only test of this process, before anything else runs.
    unsafe { std::env::set_var("RADV_PERFTEST", "sam") };
    let _ = Device::discover(BackendKind::Vulkan);
    assert_eq!(std::env::var("RADV_PERFTEST").as_deref(), Ok("sam"));
}
