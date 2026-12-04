//! `COMPUSHADY_TEST_DEBUG=1` turns on Vulkan synchronization validation, so the `SYNC-HAZARD`
//! checks of the other tests check something: within a queue, and across queues (where the
//! `queues` tests rely on it to prove the core's semaphore waits). In their own binary: the
//! hazards they provoke cannot reach another test's `clean`.
mod debug_common;

use compushady::*;
use debug_common::*;

#[test]
fn debug_devices_report_vulkan_sync_hazards() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        if !device.debug_sync_validation() {
            println!("skipped: {:?} (no validation layer with VK_EXT_validation_features, or COMPUSHADY_SYNC_VALIDATION=0)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.debug_sync_hazard(&b).unwrap();
        let messages = device.debug_messages();
        assert!(messages.iter().any(|m| m.contains("SYNC-HAZARD-WRITE-AFTER-WRITE")), "{messages:#?}");
    }
}

/// Two queues writing one buffer with no semaphore between them: the layer must report it, or
/// the `queues` tests' clean runs prove nothing about the waits the core inserts.
#[test]
fn debug_devices_report_vulkan_cross_queue_hazards() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        if !device.debug_sync_validation() || !device.capabilities().async_compute {
            println!("skipped: {:?} (needs synchronization validation and a separate compute queue)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        device.debug_cross_queue_hazard(&b).unwrap();
        let messages = device.debug_messages();
        assert!(messages.iter().any(|m| m.contains("SYNC-HAZARD-WRITE-RACING-WRITE")), "{messages:#?}");
    }
}
