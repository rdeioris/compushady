//! Debug groups and markers (spec 2026-11-28-timestamps-debugging-design §5, §8 test 5).
mod debug_common;

use compushady::*;
use debug_common::*;

/// What `LONG` with `ITER = iterations` leaves in word `i` after `runs` dispatches from zero.
fn long_expected(i: u32, iterations: u32, runs: u32) -> u32 {
    let mut word = 0u32;
    for _ in 0..runs {
        let mut v = word.wrapping_add(i);
        for _ in 0..iterations {
            v = v.wrapping_mul(1664525).wrapping_add(1013904223);
        }
        word = v;
    }
    word
}

#[test]
fn balanced_groups_submit_and_one_shots_still_work() {
    for device in devices() {
        let Some((c, data)) = long_compute(&device, 4) else {
            println!("skipped: {:?} (no DXC)", device.backend());
            continue;
        };
        gpu_buffer(&device, &[0u8; 64 * 64 * 4], 4).copy_to(&data, &CopyRegion::default()).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_label("frame 7");
        list.push_group("frame");
        list.push_group("shadows");
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.marker("cascade 0 done");
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.pop_group().unwrap();
        list.marker("between");
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // A one-shot call after a list with groups.
        c.dispatch(64, 1, 1, &[]).unwrap();
        // Two list dispatches and one one-shot, from zero: the groups did not disturb the work (review M-20).
        let words: Vec<u32> = words_of(&device, &data).into_iter().map(u32::from_le_bytes).collect();
        let expected: Vec<u32> = (0..64 * 64).map(|i| long_expected(i, 4, 3)).collect();
        assert_eq!(words, expected, "{:?}", device.backend());
        clean(&device);
    }
}

#[test]
fn unbalanced_lists_fail_at_submit_with_the_open_groups() {
    for device in devices() {
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.push_group("shadows");
        list.pop_group().unwrap();
        let e = device.submit(list).err().unwrap();
        assert!(matches!(&e, Error::Value(m) if m.contains("frame")), "{e}");
        let mut empty = device.create_command_list().unwrap();
        assert!(matches!(empty.pop_group(), Err(Error::Value(_))));
    }
}

/// A list dropped (or refused at submit) with a group open leaves nothing open on the native
/// list the next one reuses.
#[test]
fn recycled_lists_start_without_groups() {
    for device in devices() {
        let src = gpu_buffer(&device, &[7u8; 64], 0);
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        for _ in 0..3 {
            let mut list = device.create_command_list().unwrap();
            list.push_group("left open");
            list.marker("dropped");
            list.copy(&src, &b, &CopyRegion::default()).unwrap();
            assert!(device.submit(list).is_err());
            let mut list = device.create_command_list().unwrap();
            list.push_group("left open, dropped");
            drop(list);
        }
        for _ in 0..3 {
            let mut list = device.create_command_list().unwrap();
            list.push_group("balanced");
            list.copy(&src, &b, &CopyRegion::default()).unwrap();
            list.pop_group().unwrap();
            device.submit(list).unwrap().wait().unwrap();
        }
        clean(&device);
    }
}

#[test]
fn groups_inside_a_render_pass_close_inside_it() {
    for device in devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no render passes", device.backend());
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        list.push_group("opaque");
        list.marker("first draw");
        assert!(list.end_render().is_err(), "opaque is still open");
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        assert!(list.pop_group().is_err(), "frame was opened outside the pass");
        list.push_group("opaque");
        list.pop_group().unwrap();
        list.end_render().unwrap();
        list.pop_group().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

#[test]
fn vulkan_validation_messages_name_the_groups() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.push_group("frame");
        list.push_group("shadows");
        list.debug_validation_error(&b).unwrap();
        let messages = device.debug_messages();
        assert!(messages.iter().any(|m| m.contains("VUID-vkCmdFillBuffer-dstOffset-00025") && m.contains("frame > shadows")), "{messages:#?}");
    }
}
