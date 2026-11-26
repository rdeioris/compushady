use compushady::*;

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

#[test]
fn upload_copy_readback() {
    for device in devices() {
        let up = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 8, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        up.upload(b"hello!!!", 0).unwrap();
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(rb.readback(0, 0).unwrap(), b"hello!!!", "{:?}", device.backend());
    }
}

#[test]
fn texture_roundtrip() {
    for device in devices() {
        let t = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UINT)).unwrap();
        let up = device.create_buffer(BufferDesc { size: t.size().max(t.row_pitch() as u64 * 4), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: up.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let data: Vec<u8> = (0..64).collect();
        up.upload2d(&data, t.row_pitch(), 4, 4, 4).unwrap();
        up.copy_to(&t, &CopyRegion::default()).unwrap();
        t.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(rb.readback2d(t.row_pitch(), 4, 4, 4).unwrap(), data, "{:?}", device.backend());
    }
}

#[test]
fn zero_size_buffer_fails() {
    for device in devices() {
        assert!(matches!(device.create_buffer(BufferDesc::default()), Err(Error::Buffer(_))));
    }
}
