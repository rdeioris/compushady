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
        // Naming a view leaves its texture's native name alone (D3D12 views share the resource,
        // so they have no name of their own; Metal views are textures of their own).
        match device.backend() {
            BackendKind::D3D12 => {
                assert_eq!(t.debug_native_label().as_deref(), Some("albedo"));
                assert_eq!(view.debug_native_label(), None);
            }
            BackendKind::Metal => {
                assert_eq!(t.debug_native_label().as_deref(), Some("albedo"));
                assert_eq!(view.debug_native_label().as_deref(), Some("albedo mip 0"));
            }
            _ => {}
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
        if messages.is_empty() {
            println!("skipped: Vulkan: no validation layer reported the misuse (is one installed?)");
            continue;
        }
        assert!(
            messages.iter().any(|m| m.contains("VUID-vkCmdFillBuffer-dstOffset-00025") && m.contains("deliberately misused")),
            "{messages:#?}"
        );
    }
}

/// A list from the pool keeps no name of an earlier labelled list (review I-1): D3D12 reads the
/// recycled list's name back, Vulkan checks that a validation message on it does not name it.
#[test]
fn recycled_lists_lose_their_label() {
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() == Ok("1");
    for device in devices() {
        let mut list = device.create_command_list().unwrap();
        list.set_label("stale frame");
        device.submit(list).unwrap().wait().unwrap();
        match device.backend() {
            BackendKind::D3D12 => {
                let list = device.create_command_list().unwrap();
                assert_eq!(list.debug_native_label().unwrap_or_default(), "", "the recycled list kept its name");
            }
            BackendKind::Vulkan if debug => {
                let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
                let _ = device.debug_messages();
                let mut list = device.create_command_list().unwrap();
                list.debug_validation_error(&b).unwrap();
                let messages = device.debug_messages();
                if messages.is_empty() {
                    println!("skipped: Vulkan: no validation layer reported the misuse (is one installed?)");
                    continue;
                }
                assert!(messages.iter().any(|m| m.contains("VUID-vkCmdFillBuffer-dstOffset-00025")), "{messages:#?}");
                assert!(!messages.iter().any(|m| m.contains("stale frame")), "the recycled list kept its name: {messages:#?}");
            }
            b => println!("skipped: {b:?} (D3D12, or Vulkan with COMPUSHADY_TEST_DEBUG=1, only)"),
        }
    }
}

/// Queues and timestamp queries take labels: stored per queue on every backend, and read back
/// from the native object where the API can (D3D12 private data, Metal `label`).
#[test]
fn queues_and_timestamps_take_a_label() {
    for device in devices() {
        let native = matches!(device.backend(), BackendKind::D3D12 | BackendKind::Metal);
        let main = device.queue(QueueKind::Main);
        assert_eq!(main.label(), None);
        main.set_label("main queue");
        assert_eq!(main.label().as_deref(), Some("main queue"), "{:?}", device.backend());
        assert_eq!(device.queue(QueueKind::Main).label().as_deref(), Some("main queue"), "another handle of the queue");
        if native {
            assert_eq!(main.debug_native_label().as_deref(), Some("main queue"), "{:?}", device.backend());
        }
        let caps = device.capabilities();
        for (kind, own, name) in [(QueueKind::Compute, caps.async_compute, "async compute"), (QueueKind::Copy, caps.copy_queue, "streaming copies")] {
            let q = device.queue(kind);
            if !own {
                // It is the main queue: one label for both.
                assert_eq!(q.label().as_deref(), Some("main queue"), "{:?} {kind:?}", device.backend());
                continue;
            }
            q.set_label(name);
            assert_eq!(q.label().as_deref(), Some(name));
            if native {
                assert_eq!(q.debug_native_label().as_deref(), Some(name), "{:?} {kind:?}", device.backend());
            }
        }
        // On Vulkan the copy queue can be the compute queue: main keeps its own label either way.
        assert_eq!(main.label().as_deref(), Some("main queue"));
        if native {
            assert_eq!(main.debug_native_label().as_deref(), Some("main queue"));
        }
        // Labelled queues still run lists.
        let mut list = device.create_command_list().unwrap();
        list.push_group("on a named queue");
        list.pop_group().unwrap();
        main.submit(list).unwrap().wait().unwrap();
        if caps.timestamps {
            let queries = device.create_timestamps(2).unwrap();
            queries.set_label("frame timings");
            if native {
                assert_eq!(queries.debug_native_label().as_deref(), Some("frame timings"), "{:?}", device.backend());
            }
            let ticks = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.write_timestamp(&queries, 0).unwrap();
            list.write_timestamp(&queries, 1).unwrap();
            list.resolve_timestamps(&queries, 0..2, &ticks, 0).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            if caps.copy_timestamps {
                // The copy queue's own native object (D3D12) is made at its first write: it takes the label then.
                let mut list = device.create_command_list_for(QueueKind::Copy).unwrap();
                list.write_timestamp(&queries, 0).unwrap();
                device.submit(list).unwrap().wait().unwrap();
            }
        }
        clean(&device);
    }
}

const RT_LIBRARY: &str = r#"
RWStructuredBuffer<uint> result : register(u0);
struct Payload { float value; };
[shader("raygeneration")] void raygen() { result[DispatchRaysIndex().x] = 1; }
[shader("miss")] void miss(inout Payload p) { p.value = 0; }
"#;

/// Acceleration structures and ray tracing pipelines take labels cleanly (review M-4): their
/// own native objects are named (the AS handle and storage, the state object or pipeline and
/// its shader table).
#[test]
fn ray_tracing_objects_take_a_label() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        let caps = device.capabilities();
        if !caps.raytracing {
            println!("skipped: {:?} has no ray tracing", device.backend());
            continue;
        }
        let tri = gpu_buffer(&device, &bytes(&[0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]), 0);
        let blas = device.create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        blas.set_label("unit triangle");
        let tlas = device.create_tlas(1).unwrap();
        tlas.resource().set_label("scene");
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        if caps.raytracing_pipeline {
            let out = device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() }).unwrap();
            let rt = device.create_raytracer(&shaders::hlsl(RT_LIBRARY, "", "lib_6_3"), RayTracerDesc { miss: &["miss"], uav: &[&out], ..Default::default() }).unwrap();
            rt.set_label("primary rays");
            rt.dispatch_rays(1, 1, 1, &[]).unwrap();
        } else {
            println!("skipped: {:?} has no ray tracing pipelines", device.backend());
        }
        clean(&device);
    }
}

/// Labels set while other threads create and destroy devices: Vulkan's loader walks the devices
/// of the whole process to name an object, and crashed on one being destroyed.
#[test]
fn labels_while_devices_come_and_go() {
    use std::sync::atomic::{AtomicBool, Ordering};
    for device in devices() {
        let backend = device.backend();
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
                    let mut i = 0u32;
                    while !done.load(Ordering::Relaxed) {
                        b.set_label(&format!("buffer {i}"));
                        i += 1;
                    }
                });
            }
            let others: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        for _ in 0..8 {
                            // Discovery is cheap: opening the device is what the list needs.
                            let Ok(other) = Device::best(backend) else { return };
                            let _ = other.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
                        }
                    })
                })
                .collect();
            let results: Vec<_> = others.into_iter().map(|t| t.join()).collect();
            // Before the checks: the labelling threads end whatever happened.
            done.store(true, Ordering::Relaxed);
            for r in results {
                r.unwrap_or_else(|_| panic!("{backend:?}: opening a device"));
            }
        });
        clean(&device);
    }
}
