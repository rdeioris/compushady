//! Waits across devices take the direct route, a SYNC_FD, and close it. Alone in its process: it
//! counts threads and open files, and a queue another thread is using sends a wait to the relay.
#![cfg(target_os = "linux")]
#[path = "cross_device_common/mod.rs"]
mod cross_device_common;
#[path = "debug_common/mod.rs"]
mod debug_common;

use cross_device_common::*;
use debug_common::clean;

fn open_files() -> usize {
    std::fs::read_dir("/proc/self/fd").unwrap().count()
}

/// The relay threads, which live as long as their source device. Linux cuts names to 15 bytes.
fn relays() -> usize {
    let name = |task: &std::fs::DirEntry| std::fs::read_to_string(task.path().join("comm")).unwrap_or_default();
    std::fs::read_dir("/proc/self/task").unwrap().filter(|t| name(t.as_ref().unwrap()).trim_end() == &"compushady-relay"[..15]).count()
}

#[test]
fn no_relay_and_no_file_left_open() {
    if std::env::var("COMPUSHADY_CROSS_DEVICE_RELAY").is_ok_and(|v| v == "1") {
        println!("skipped: the relay is forced");
        return;
    }
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        // The drivers open what they need.
        ping_pong(&a, &b, &x, &y, 20).wait().unwrap();
        let before = open_files();
        ping_pong(&a, &b, &x, &y, 200).wait().unwrap();
        let after = open_files();
        assert_eq!(relays(), 0, "a wait took the relay");
        assert!(after <= before, "{before} open files before, {after} after");
        assert!(words(&x) == expected(220));
        clean(&a);
        clean(&b);
    }
}
