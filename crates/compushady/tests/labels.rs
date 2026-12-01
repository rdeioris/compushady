//! Labels (spec 2026-11-28-timestamps-debugging-design §4, §8 test 4).
mod debug_common;

use compushady::*;
use debug_common::*;

#[test]
fn label_returns_what_set_label_stored() {
    for device in devices() {
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        assert_eq!(b.label(), None);
        b.set_label("shadow cascades");
        assert_eq!(b.label().as_deref(), Some("shadow cascades"), "{:?}", device.backend());
        // Clones share the label; a later call replaces it.
        let clone = b.clone();
        clone.set_label("cascades v2");
        assert_eq!(b.label().as_deref(), Some("cascades v2"));
        let t = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        t.set_label("albedo");
        assert_eq!(t.label().as_deref(), Some("albedo"));
        // The backend's own name, where it can be read back (D3D12 private data, Metal `label`).
        if matches!(device.backend(), BackendKind::D3D12 | BackendKind::Metal) {
            assert_eq!(b.debug_native_label().as_deref(), Some("cascades v2"), "{:?}", device.backend());
            assert_eq!(t.debug_native_label().as_deref(), Some("albedo"));
        }
        // Pipelines, samplers, heaps and lists take labels on every backend.
        device.create_sampler(SamplerDesc::default()).unwrap().set_label("linear clamp");
        let mut list = device.create_command_list().unwrap();
        list.set_label("frame 1");
        assert_eq!(list.label(), "frame 1");
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// The native naming paths of the other objects run cleanly (validation layers check the
/// handles and their types): a view, a pipeline, a heap and a descriptor heap.
#[test]
fn every_object_takes_a_label() {
    for device in devices() {
        let t = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        t.set_label("albedo");
        let view = t.mip_view(0).unwrap();
        assert_eq!(view.label(), None, "{:?}: a view has its own label", device.backend());
        view.set_label("albedo mip 0");
        assert_eq!(view.label().as_deref(), Some("albedo mip 0"));
        assert_eq!(t.label().as_deref(), Some("albedo"));
        // Naming a view leaves its texture's native name alone (D3D12 views share the resource).
        if matches!(device.backend(), BackendKind::D3D12 | BackendKind::Metal) {
            assert_eq!(t.debug_native_label().as_deref(), Some("albedo"), "{:?}", device.backend());
        }
        if device.capabilities().heaps {
            device.create_heap(HeapType::Default, 1 << 16).unwrap().set_label("placed resources");
        }
        match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 1 }) {
            Ok(heap) => heap.set_label("bindless table"),
            Err(e) => println!("skipped: {:?}: descriptor heap ({e})", device.backend()),
        }
        if let Some((c, _data)) = long_compute(&device, 1) {
            c.set_label("long loop");
            let mut list = device.create_command_list().unwrap();
            list.set_label("one dispatch");
            list.dispatch(&c, 1, 1, 1, &[]).unwrap();
            device.submit(list).unwrap().wait().unwrap();
        }
        clean(&device);
    }
}

#[test]
fn vulkan_validation_messages_name_the_label() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        b.set_label("deliberately misused");
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.debug_validation_error(&b).unwrap();
        let messages = device.debug_messages();
        assert!(
            messages.iter().any(|m| m.contains("VUID-vkCmdFillBuffer-dstOffset-00025") && m.contains("deliberately misused")),
            "{messages:#?}"
        );
    }
}
