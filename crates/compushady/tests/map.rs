//! `Resource::map`: the CPU address of Upload and Readback buffers.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn buffer(device: &Device, size: u64, heap_type: HeapType) -> Buffer {
    device.create_buffer(BufferDesc { size, heap_type, ..Default::default() }).unwrap()
}

/// Devices that map; wgpu must refuse.
fn mapping(device: &Device) -> bool {
    if device.backend() != BackendKind::Wgpu {
        return true;
    }
    assert!(matches!(buffer(device, 8, HeapType::Upload).map(), Err(Error::Unsupported(_))));
    false
}

#[test]
fn written_through_the_mapping_reaches_the_gpu() {
    for device in devices().into_iter().filter(mapping) {
        let up = buffer(&device, 8, HeapType::Upload);
        let gpu = buffer(&device, 8, HeapType::Default);
        let rb = buffer(&device, 8, HeapType::Readback);
        let mut m = up.map().unwrap();
        assert_eq!(m.len(), 8);
        unsafe { m.as_mut_slice() }.copy_from_slice(b"mapped!!");
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(rb.readback(0, 0).unwrap(), b"mapped!!", "{:?}", device.backend());
        // and the readback buffer's own mapping shows the same bytes
        let read = rb.map().unwrap();
        assert_eq!(unsafe { read.as_slice() }, b"mapped!!", "{:?}", device.backend());
        // uploads and readbacks still work on a mapped buffer
        up.upload(b"again", 0).unwrap();
        assert_eq!(unsafe { &m.as_slice()[..5] }, b"again", "{:?}", device.backend());
    }
}

#[test]
fn the_mapping_is_stable_and_outlives_the_handle() {
    for device in devices().into_iter().filter(mapping) {
        let up = buffer(&device, 16, HeapType::Upload);
        up.upload(&[7; 16], 0).unwrap();
        let a = up.map().unwrap();
        let b = up.map().unwrap();
        assert_eq!(a.as_ptr(), b.as_ptr(), "{:?}", device.backend());
        drop(b);
        drop(up);
        assert_eq!(unsafe { a.as_slice() }, [7; 16], "{:?}", device.backend());
    }
}

#[test]
fn buffers_placed_in_one_heap_map_apart() {
    for device in devices().into_iter().filter(mapping) {
        if !device.capabilities().heaps {
            continue;
        }
        let Ok(heap) = device.create_heap(HeapType::Upload, 1 << 17) else {
            eprintln!("{:?}: no upload heaps", device.backend());
            continue;
        };
        let a = device.create_buffer_placed(BufferDesc { size: 64, heap_type: HeapType::Upload, ..Default::default() }, Some((&heap, 0))).unwrap();
        let b = device.create_buffer_placed(BufferDesc { size: 64, heap_type: HeapType::Upload, ..Default::default() }, Some((&heap, 1 << 16))).unwrap();
        let (mut ma, mut mb) = (a.map().unwrap(), b.map().unwrap());
        assert_ne!(ma.as_ptr(), mb.as_ptr(), "{:?}", device.backend());
        unsafe { ma.as_mut_slice() }.fill(1);
        unsafe { mb.as_mut_slice() }.fill(2);
        assert_eq!(a.readback(0, 0).unwrap(), [1; 64], "{:?}", device.backend());
        assert_eq!(b.readback(0, 0).unwrap(), [2; 64], "{:?}", device.backend());
    }
}

#[test]
fn what_cannot_be_mapped() {
    for device in devices().into_iter().filter(mapping) {
        let b = device.backend();
        assert!(matches!(buffer(&device, 8, HeapType::Default).map(), Err(Error::Value(_))), "{b:?}");
        let texture = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        assert!(matches!(texture.map(), Err(Error::Value(_))), "{b:?}");
        let up = buffer(&device, 512, HeapType::Upload);
        if let Ok(view) = up.buffer_view(&BufferViewDesc { offset: 256, size: 256, ..Default::default() }) {
            assert!(matches!(view.map(), Err(Error::Value(_))), "{b:?}");
        }
    }
}
