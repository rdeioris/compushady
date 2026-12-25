use compushady::*;

use crate::common::{f32_bytes, read_texture, texel};

/// A triangle pointing up, colored by a uniform buffer seen by the fragment stage.
const TRIANGLE: &str = r#"
struct Params { color: vec4<f32> }
@group(0) @binding(0) var<uniform> params: Params;

@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(0.0, 0.6), vec2<f32>(0.6, -0.6), vec2<f32>(-0.6, -0.6));
    return vec4<f32>(p[id], 0.0, 1.0);
}

@fragment
fn ps() -> @location(0) vec4<f32> {
    return params.color;
}
"#;

portable_test!(
    async fn clear_and_draw_a_triangle(device) {
        if !device.capabilities().rasterizer {
            return;
        }
        let target = device.create_texture(TextureDesc::d2(64, 64, Format::R8G8B8A8_UNORM)).unwrap();
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&f32_bytes(&[0.0, 1.0, 0.0, 1.0]), 0).unwrap();
        let r = device
            .create_rasterizer(&shaders::wgsl(TRIANGLE, "vs"), &shaders::wgsl(TRIANGLE, "ps"), RasterizerDesc { rtv: &[&target], cbv: &[&params], ..Default::default() })
            .unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        let rows = read_texture(&device, &target).await;
        let (green, black) = ([0, 255, 0, 255], [0, 0, 0, 255]);
        assert_eq!(texel(&rows, 64, 32, 32), green, "{:?}: centre", device.backend());
        assert_eq!(texel(&rows, 64, 20, 45), green, "{:?}: base", device.backend());
        assert_eq!(texel(&rows, 64, 20, 19), black, "{:?}: apex side", device.backend());
        assert_eq!(texel(&rows, 64, 0, 0), black, "{:?}: corner", device.backend());
    }
);

/// Both stages in one text, as an application writes them for WebGPU: resources in two groups,
/// a vertex stream and an instance stream, and the instance's index.
#[cfg(target_arch = "wasm32")]
const LAID_OUT: &str = r#"
struct Params { tint: vec4<f32> }
@group(0) @binding(3) var<uniform> params: Params;
@group(1) @binding(0) var layers: texture_2d_array<f32>;
@group(1) @binding(2) var layers_sampler: sampler;

struct V { @builtin(position) position: vec4<f32>, @location(0) @interpolate(flat) layer: u32, @location(1) uv: vec2<f32> }

@vertex
fn vs_quad(@location(0) corner: vec2<f32>, @location(1) shift: vec2<f32>, @builtin(instance_index) instance: u32) -> V {
    return V(vec4<f32>(corner * 0.4 + shift, 0.0, 1.0), instance, corner);
}

@fragment
fn fs_quad(v: V) -> @location(0) vec4<f32> {
    return textureSampleLevel(layers, layers_sampler, v.uv, v.layer, 0.0) * params.tint;
}
"#;

#[cfg(target_arch = "wasm32")]
portable_test!(
    async fn laid_out_wgsl_draws_instances_from_the_first_and_resolves(device) {
        use compushady::shaders::{wgsl_laid_out, WgslBinding, WgslBindingType as T, WgslLayout};
        let layout = std::sync::Arc::new(WgslLayout::new(vec![
            WgslBinding { group: 0, binding: 3, visibility: 2, ty: T::Uniform { dynamic: None } },
            WgslBinding { group: 1, binding: 0, visibility: 2, ty: T::Texture { sample_type: "float", dimension: "2d-array", multisampled: false } },
            WgslBinding { group: 1, binding: 2, visibility: 2, ty: T::Sampler("filtering") },
        ]));
        let source: std::sync::Arc<str> = LAID_OUT.into();
        let (vs, fs) = (wgsl_laid_out(source.clone(), "vs_quad", layout.clone()), wgsl_laid_out(source, "fs_quad", layout));

        let tint = device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
        tint.queue_write(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]), 0).unwrap();
        // Layers red, green and blue.
        let layers = device.create_texture(TextureDesc { slices: 3, ..TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM) }).unwrap();
        let pixels = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        for (slice, color) in [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255u8]].into_iter().enumerate() {
            pixels.upload(&color, 0).unwrap();
            pixels.copy_to(&layers, &CopyRegion { dst_slice: slice as u32, ..Default::default() }).unwrap();
        }
        let sampler = device.create_sampler(SamplerDesc::default()).unwrap();
        let corners = device.create_buffer(BufferDesc { size: 32, ..Default::default() }).unwrap();
        corners.queue_write(&f32_bytes(&[-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]), 0).unwrap();
        // Instance 0 covers the centre: it must not be drawn.
        let shifts = device.create_buffer(BufferDesc { size: 24, ..Default::default() }).unwrap();
        shifts.queue_write(&f32_bytes(&[0.0, 0.0, -0.5, 0.0, 0.5, 0.0]), 0).unwrap();
        let indices = device.create_buffer(BufferDesc { size: 12, index_only: true, ..Default::default() }).unwrap();
        // Written twice: the draw reads the second.
        indices.queue_write(&[0; 12], 0).unwrap();
        indices.queue_write(&[0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(), 0).unwrap();

        let format = Format::R8G8B8A8_UNORM;
        let samples = 4;
        let r = device
            .create_rasterizer(
                &vs,
                &fs,
                RasterizerDesc {
                    rtv_formats: &[format],
                    named: &[("g0b3", &tint), ("g1b0", &layers)],
                    named_samplers: &[("g1b2", &sampler)],
                    cull: CullMode::None,
                    samples,
                    vertex_buffers: &[
                        VertexBufferLayout { stride: 8, per_instance: false, attributes: &[VertexAttribute { location: 0, format: AttributeFormat::Float32x2, offset: 0 }] },
                        VertexBufferLayout { stride: 8, per_instance: true, attributes: &[VertexAttribute { location: 1, format: AttributeFormat::Float32x2, offset: 0 }] },
                    ],
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        let many = device.create_texture(TextureDesc { samples, ..TextureDesc::d2(64, 64, format) }).unwrap();
        let one = device.create_texture(TextureDesc::d2(64, 64, format)).unwrap();
        for _ in 0..2 {
            let mut list = device.create_command_list().unwrap();
            let color = [ColorTarget { view: &many, load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: false, resolve: Some(&one) }];
            list.begin_render(&RenderPassDesc { color: &color, depth: None }).unwrap();
            list.set_vertex_buffer(0, &corners, 0).unwrap();
            list.set_vertex_buffer(1, &shifts, 0).unwrap();
            list.set_index_buffer(&indices, 0, IndexFormat::U16).unwrap();
            list.draw_indexed(&r, 6, 1, 0, 0, 1, &[]).unwrap();
            list.draw_indexed(&r, 6, 1, 0, 0, 2, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap();
        }
        let rows = read_texture(&device, &one).await;
        assert_eq!(texel(&rows, 64, 16, 32), [0, 255, 0, 255], "instance 1");
        assert_eq!(texel(&rows, 64, 48, 32), [0, 0, 255, 255], "instance 2");
        assert_eq!(texel(&rows, 64, 32, 32), [0, 0, 0, 255], "instance 0 is not drawn");
        assert_eq!(texel(&rows, 64, 0, 0), [0, 0, 0, 255], "corner");
    }
);

// A page's ImageBitmap over part of a texture, and on WebGPU into a page's own GPUTexture.
#[cfg(target_arch = "wasm32")]
portable_test!(
    async fn image_bitmaps_copy_into_textures(device) {
        let promise = js_sys::eval("createImageBitmap(new ImageData(new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 255, 255]), 2, 1))").unwrap();
        let bitmap = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(promise)).await.unwrap();
        let texture = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        texture.copy_image_bitmap(&bitmap).unwrap();
        let rows = read_texture(&device, &texture).await;
        assert_eq!(texel(&rows, 4, 0, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&rows, 4, 1, 0), [0, 0, 255, 255]);
        let small = device.create_texture(TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM)).unwrap();
        assert!(small.copy_image_bitmap(&bitmap).is_err(), "a bitmap larger than the texture");
        #[cfg(feature = "webgpu-wgsl")]
        if device.backend() == BackendKind::WebGpu {
            let make = js_sys::Function::new_with_args("d", "return d.createTexture({ size: [4, 4], format: 'rgba8unorm', usage: 0x17 })");
            let page = make.call1(&wasm_bindgen::JsValue::NULL, &device.webgpu_device().unwrap()).unwrap();
            let adopted = device.adopt_webgpu_texture(&page).unwrap();
            adopted.copy_image_bitmap(&bitmap).unwrap();
            let rows = read_texture(&device, &adopted).await;
            assert_eq!(texel(&rows, 4, 1, 0), [0, 0, 255, 255], "adopted");
        }
    }
);
