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
