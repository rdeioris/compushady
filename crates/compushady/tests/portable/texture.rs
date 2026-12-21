use compushady::*;

use crate::common::{read_texture, texel};

portable_test!(
    /// Rows of 64 RGBA8 texels are 256 bytes: the copy pitch of every backend.
    async fn buffer_to_texture_to_buffer(device) {
        let (w, h) = (64u32, 8u32);
        let pixels: Vec<u8> = (0..w * h).flat_map(|i| [i as u8, (i >> 8) as u8, 0x5a, 0xff]).collect();
        let texture = device.create_texture(TextureDesc::d2(w, h, Format::R8G8B8A8_UNORM)).unwrap();
        let up = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload2d(&pixels, texture.row_pitch(), w, h, 4).unwrap();
        up.copy_to(&texture, &CopyRegion::default()).unwrap();
        assert!(read_texture(&device, &texture).await == pixels, "{:?}", device.backend());
    }
);

portable_test!(
    /// A compute shader writing a storage texture, read back through a buffer.
    async fn compute_writes_a_storage_texture(device) {
        if !device.capabilities().compute {
            return;
        }
        const FILL: &str = r#"
@group(0) @binding(0) var image: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(image, vec2<i32>(id.xy), vec4<f32>(f32(id.x) / 255.0, f32(id.y) / 255.0, 1.0, 1.0));
}
"#;
        let texture = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let compute = device.create_compute(&shaders::wgsl(FILL, "main"), ComputeDesc { uav: &[&texture], ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
        compute.dispatch(2, 2, 1, &[]).unwrap();
        let rows = read_texture(&device, &texture).await;
        assert_eq!(texel(&rows, 16, 0, 0), [0, 0, 255, 255], "{:?}", device.backend());
        assert_eq!(texel(&rows, 16, 5, 11), [5, 11, 255, 255], "{:?}", device.backend());
        assert_eq!(texel(&rows, 16, 15, 15), [15, 15, 255, 255], "{:?}", device.backend());
    }
);
