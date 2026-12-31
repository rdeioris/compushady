use compushady::*;

use crate::common::read;

portable_test!(
    async fn upload_copy_readback(device) {
        let up = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 8, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        up.upload(b"hello!!!", 0).unwrap();
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(read(&rb).await, b"hello!!!", "{:?}", device.backend());
    }
);

portable_test!(
    async fn unaligned_uploads_keep_the_bytes_around_them(device) {
        let up = device.create_buffer(BufferDesc { size: 20, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let gpu = device.create_buffer(BufferDesc { size: 20, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 20, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        up.upload(&[1; 20], 0).unwrap();
        up.upload(&[9, 9, 9], 5).unwrap();
        up.upload(&[7], 17).unwrap();
        let expected = [1, 1, 1, 1, 1, 9, 9, 9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 1, 1];
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(read(&rb).await, expected, "{:?}", device.backend());
        assert_eq!(rb.readback_async(3, 4).await.unwrap(), expected[4..7], "{:?}", device.backend());
    }
);

portable_test!(
    async fn readback_out_of_bounds_is_refused(device) {
        let rb = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        assert!(matches!(rb.readback_async(4, 6).await, Err(Error::Value(_))), "{:?}", device.backend());
        assert!(matches!(rb.readback_async(16, 0).await, Err(Error::Value(_))), "{:?}", device.backend());
    }
);

portable_test!(
    async fn timestamps_go_up_and_unwritten_slots_read_zero(device) {
        if !device.capabilities().timestamps {
            assert!(matches!(device.create_timestamps(2), Err(Error::Unsupported(_))), "{:?}", device.backend());
            return;
        }
        assert!(device.timestamp_period_ns() > 0.0, "{:?}", device.backend());
        let q = device.create_timestamps(4).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 40, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        for i in 0..3 {
            list.write_timestamp(&q, i).unwrap();
        }
        list.resolve_timestamps(&q, 0..4, &rb, 8).unwrap();
        // Outside browsers a readback does not wait for the work that writes its buffer.
        device.submit(list).unwrap().await.unwrap();
        let t: Vec<u64> = read(&rb).await.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(t[1] > 0 && t[1] <= t[2] && t[2] <= t[3], "{:?}: {t:?}", device.backend());
        assert_eq!(t[4], 0, "{:?}: never written", device.backend());
    }
);
