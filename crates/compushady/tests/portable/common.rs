use compushady::*;

#[cfg(not(target_arch = "wasm32"))]
pub fn native_devices() -> Vec<Device> {
    BackendKind::for_tests().into_iter().filter_map(|b| Device::best(b).ok()).collect()
}

#[cfg(target_arch = "wasm32")]
pub async fn web_device() -> Device {
    // Set when the tests are built: a browser has no environment.
    let kind = option_env!("COMPUSHADY_TEST_WEB_BACKEND").map_or(BackendKind::platform_default(), |b| BackendKind::from_name(b).expect("COMPUSHADY_TEST_WEB_BACKEND"));
    let device = Device::request_async(kind).await.unwrap_or_else(|e| panic!("no {kind:?} device: {e}"));
    assert_eq!(device.backend(), kind);
    device
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The contents of `buffer` (Readback or Upload), without blocking.
pub async fn read(buffer: &Buffer) -> Vec<u8> {
    buffer.readback_async(0, 0).await.unwrap_or_else(|e| panic!("readback: {e}"))
}

/// The rows of a 2D texture of 4-byte texels, tightly packed (`width * 4` bytes each).
pub async fn read_texture(device: &Device, texture: &Texture) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    texture.copy_to(&rb, &CopyRegion::default()).unwrap();
    let all = read(&rb).await;
    let (w, h, pitch) = (texture.info().width() as usize, texture.info().height() as usize, texture.row_pitch() as usize);
    (0..h).flat_map(|y| all[y * pitch..][..w * 4].to_vec()).collect()
}

/// The texel at `(x, y)` of what [`read_texture`] returned for a texture `width` wide.
pub fn texel(rows: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    rows[((y * width + x) * 4) as usize..][..4].try_into().unwrap()
}
