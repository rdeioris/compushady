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
fn unaligned_uploads_keep_the_bytes_around_them() {
    for device in devices() {
        let up = device.create_buffer(BufferDesc { size: 20, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 20, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 20, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        up.upload(&[1; 20], 0).unwrap();
        up.upload(&[9, 9, 9], 5).unwrap();
        up.upload(&[7], 17).unwrap();
        let expected = [1, 1, 1, 1, 1, 9, 9, 9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 1, 1];
        // The Upload buffer itself, and what a copy of it sees.
        assert_eq!(up.readback(0, 0).unwrap(), expected, "{:?}", device.backend());
        assert_eq!(up.readback(3, 4).unwrap(), expected[4..7], "{:?}", device.backend());
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(rb.readback(0, 0).unwrap(), expected, "{:?}", device.backend());
    }
}

#[test]
fn more_upload_memory_than_a_bar_holds() {
    // 320 MB of upload buffers: more than a PCIe BAR without resizable BAR (256 MB), so on
    // Vulkan the host-visible VRAM fills up and the later buffers fall back to system memory.
    const SIZE: usize = 64 << 20;
    for device in devices() {
        let gpu = device.create_buffer(BufferDesc { size: SIZE as u64, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: SIZE as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let ups: Vec<Buffer> = (1..=5u8)
            .map(|i| {
                let up = device.create_buffer(BufferDesc { size: SIZE as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
                up.upload(&vec![i; SIZE], 0).unwrap();
                up
            })
            .collect();
        for (i, up) in (1..=5u8).zip(&ups) {
            up.copy_to(&gpu, &CopyRegion::default()).unwrap();
            gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
            let out = rb.readback(0, 0).unwrap();
            assert!(out.len() == SIZE && out.iter().all(|&b| b == i), "{:?}: buffer {i}", device.backend());
        }
    }
}

#[test]
fn empty_reads_at_the_end_of_a_buffer() {
    for device in devices() {
        for heap_type in [HeapType::Upload, HeapType::Readback] {
            let buf = device.create_buffer(BufferDesc { size: 20, heap_type, ..Default::default() }).unwrap();
            assert_eq!(buf.readback(0, 20).unwrap(), Vec::<u8>::new(), "{:?}: {heap_type:?}", device.backend());
            buf.readback_into(&mut [], 20).unwrap();
        }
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

/// Typed buffers keep the formats of earlier releases, on every backend.
#[test]
fn typed_buffers_take_legacy_formats() {
    for device in devices() {
        let b = device.backend();
        let typed = |format| device.create_buffer(BufferDesc { size: 64, format: Some(format), ..Default::default() });
        for format in [Format::R9G9B9E5_SHAREDEXP, Format::R11G11B10_FLOAT, Format::BC1_UNORM, Format::NV12, Format::D24_UNORM_S8_UINT] {
            assert!(matches!(typed(format), Err(Error::Buffer(_))), "{b:?} {format:?}");
        }
        typed(Format::R32_FLOAT).unwrap();
    }
}

#[test]
fn reading_nothing_at_the_end() {
    for device in devices() {
        let up = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&[1; 16], 0).unwrap();
        assert_eq!(up.readback(0, 16).unwrap(), b"", "{:?}", device.backend());
        up.readback_into(&mut [], 16).unwrap();
    }
}
