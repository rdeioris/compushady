//! Variable rate shading: a rate per draw, a rate per tile from a shading rate image, the
//! capabilities and what is refused. Devices without the capability check the refusals only.
//!
//! With `COMPUSHADY_TEST_DEBUG=1` devices are created with validation, and every test fails on
//! a validation report.
mod debug_common;

use compushady::*;
use debug_common::*;

const SIZE: u32 = 64;

/// A full-screen triangle whose colour changes with every pixel: red grows with the column,
/// green with the row. Shaded once for a block of pixels, the block gets one colour.
const SHADER: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}
float4 ps(float4 pos : SV_Position) : SV_Target
{
    return float4(pos.xy / 64.0, 0, 1);
}
"#;

fn raster_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices().into_iter().filter(|d| d.capabilities().rasterizer).collect()
}

fn pipeline(device: &Device, target: &Texture) -> Rasterizer {
    device
        .create_rasterizer(&shaders::hlsl(SHADER, "vs", "vs_6_0"), &shaders::hlsl(SHADER, "ps", "ps_6_0"), RasterizerDesc { rtv: &[target], cull: CullMode::None, ..Default::default() })
        .unwrap()
}

fn target(device: &Device) -> Texture {
    device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM)).unwrap()
}

/// The red and green bytes of every pixel, row by row.
fn pixels(device: &Device, target: &Texture) -> Vec<[u8; 2]> {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(target.row_pitch(), SIZE, SIZE, 4).unwrap().chunks(4).map(|p| [p[0], p[1]]).collect()
}

/// Whether every `w` x `h` block of columns `columns` has one colour.
fn constant(pixels: &[[u8; 2]], columns: std::ops::Range<u32>, (w, h): (u32, u32)) -> bool {
    let at = |x: u32, y: u32| pixels[(y * SIZE + x) as usize];
    (0..SIZE).all(|y| columns.clone().all(|x| at(x, y) == at(x - x % w, y - y % h)))
}

/// What a rate must give in `columns`: one colour per block, and (the shader changing with
/// every pixel) not one colour per block twice as wide or twice as high.
fn shaded_at(pixels: &[[u8; 2]], columns: std::ops::Range<u32>, rate: ShadingRate) -> bool {
    let (w, h) = rate.size();
    constant(pixels, columns.clone(), (w, h)) && !constant(pixels, columns.clone(), (w * 2, h)) && !constant(pixels, columns, (w, h * 2))
}

#[test]
fn capabilities_and_limits_agree() {
    for device in devices() {
        let (backend, caps, limits) = (device.backend(), device.capabilities(), device.shading_rate_limits());
        println!("{backend:?} ({}): {limits:?}", device.info().name);
        assert_eq!(caps.shading_rate, limits.is_some(), "{backend:?}");
        assert_eq!(caps.shading_rate_image, limits.is_some_and(|l| l.image), "{backend:?}");
        if matches!(backend, BackendKind::Metal | BackendKind::Wgpu) {
            assert!(limits.is_none(), "{backend:?}");
        }
        let Some(limits) = limits else {
            assert!(matches!(device.create_shading_rate_image(SIZE, SIZE), Err(Error::Unsupported(_))), "{backend:?}");
            continue;
        };
        for rate in [ShadingRate::R1x1, ShadingRate::R2x1, ShadingRate::R2x2] {
            assert!(limits.supports(rate), "{backend:?}: {rate:?}");
        }
        if limits.image {
            assert!(matches!(limits.image_tile_size, 8 | 16 | 32), "{backend:?}: {}", limits.image_tile_size);
            let tiles = SIZE.div_ceil(limits.image_tile_size);
            assert_eq!(limits.image_size(SIZE, SIZE), Some((tiles, tiles)));
            assert_eq!(limits.image_size(SIZE + 1, 1), Some((tiles + 1, 1)));
            let image = device.create_shading_rate_image(SIZE, SIZE).unwrap();
            assert_eq!((image.info().width(), image.info().height(), image.info().texture.unwrap().format), (tiles, tiles, SHADING_RATE_IMAGE_FORMAT));
        } else {
            assert_eq!((limits.image_tile_size, limits.image_size(SIZE, SIZE)), (0, None));
            assert!(matches!(device.create_shading_rate_image(SIZE, SIZE), Err(Error::Unsupported(_))), "{backend:?}");
        }
        clean(&device);
    }
}

#[test]
fn image_values_are_the_native_encoding() {
    let values: Vec<u8> = ShadingRate::ALL.iter().map(|r| r.image_value()).collect();
    assert_eq!(values, [0x0, 0x1, 0x4, 0x5, 0x6, 0x9, 0xa]);
    for rate in ShadingRate::ALL {
        assert_eq!(ShadingRate::from_image_value(rate.image_value()), Some(rate));
        assert_eq!(ShadingRate::from_size(rate.size().0, rate.size().1), Some(rate));
        assert_eq!(ShadingRate::ALL[rate.index() as usize], rate);
    }
    assert_eq!((ShadingRate::from_image_value(0x2), ShadingRate::from_size(4, 1)), (None, None));
}

#[test]
fn without_the_capability_everything_is_refused() {
    for device in raster_devices() {
        if device.capabilities().shading_rate {
            continue;
        }
        let backend = device.backend();
        let target = target(&device);
        let r = pipeline(&device, &target);
        assert!(matches!(r.draw_shaded(Shading::Rate(ShadingRate::R2x2), 3, 1, 0, 0, &[]), Err(Error::Unsupported(_))), "{backend:?}");
        // even the rate every draw has anyway: the call is the capability's
        assert!(matches!(r.draw_shaded(Shading::Rate(ShadingRate::R1x1), 3, 1, 0, 0, &[]), Err(Error::Unsupported(_))), "{backend:?}");
        assert!(matches!(r.draw_shaded(Shading::Image(&target), 3, 1, 0, 0, &[]), Err(Error::Unsupported(_))), "{backend:?}");
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        assert!(matches!(list.set_shading_rate(ShadingRate::R2x2), Err(Error::Unsupported(_))), "{backend:?}");
        assert!(matches!(list.set_shading_rate_image(&target), Err(Error::Unsupported(_))), "{backend:?}");
        // the refusals leave the list usable
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(shaded_at(&pixels(&device, &target), 0..SIZE, ShadingRate::R1x1), "{backend:?}");
        println!("{backend:?}: no variable rate shading, refusals checked");
    }
}

#[test]
fn a_draw_is_shaded_at_its_rate() {
    for device in raster_devices() {
        let Some(limits) = device.shading_rate_limits() else { continue };
        let backend = device.backend();
        let target = target(&device);
        let r = pipeline(&device, &target);

        r.draw(3, 1, 0, 0, &[]).unwrap();
        let fine = pixels(&device, &target);
        assert!(shaded_at(&fine, 0..SIZE, ShadingRate::R1x1), "{backend:?}: 1x1");

        r.draw_shaded(Shading::Rate(ShadingRate::R2x2), 3, 1, 0, 0, &[]).unwrap();
        let coarse = pixels(&device, &target);
        assert!(shaded_at(&coarse, 0..SIZE, ShadingRate::R2x2), "{backend:?}: 2x2");
        assert_ne!(fine, coarse, "{backend:?}");

        // the rate does not outlive its draw
        r.draw(3, 1, 0, 0, &[]).unwrap();
        assert_eq!(pixels(&device, &target), fine, "{backend:?}: 1x1 again");
        r.draw_shaded(Shading::Rate(ShadingRate::R1x1), 3, 1, 0, 0, &[]).unwrap();
        assert_eq!(pixels(&device, &target), fine, "{backend:?}: an explicit 1x1");

        for rate in ShadingRate::ALL {
            if limits.supports(rate) {
                r.draw_shaded(Shading::Rate(rate), 3, 1, 0, 0, &[]).unwrap();
                assert!(shaded_at(&pixels(&device, &target), 0..SIZE, rate), "{backend:?}: {rate:?}");
            } else {
                assert!(matches!(r.draw_shaded(Shading::Rate(rate), 3, 1, 0, 0, &[]), Err(Error::Unsupported(_))), "{backend:?}: {rate:?}");
                println!("{backend:?}: no {rate:?}");
            }
        }
        clean(&device);
    }
}

#[test]
fn a_pass_changes_rate_between_draws() {
    for device in raster_devices() {
        if !device.capabilities().shading_rate {
            continue;
        }
        let backend = device.backend();
        let target = target(&device);
        let r = pipeline(&device, &target);
        let half = SIZE / 2;
        let check = |what: &str| {
            let p = pixels(&device, &target);
            assert!(shaded_at(&p, 0..half / 2, ShadingRate::R1x1), "{backend:?} {what}: 1x1");
            assert!(shaded_at(&p, half / 2..half, ShadingRate::R2x1), "{backend:?} {what}: 2x1");
            assert!(shaded_at(&p, half..SIZE, ShadingRate::R2x2), "{backend:?} {what}: 2x2");
        };
        let mut list = device.create_command_list().unwrap();
        pass(&mut list, &target, &r);
        // a draw after the pass, in the same list, is at 1x1 again
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert!(shaded_at(&pixels(&device, &target), 0..SIZE, ShadingRate::R1x1), "{backend:?}: after the pass");

        let mut list = device.create_command_list().unwrap();
        pass(&mut list, &target, &r);
        device.submit(list).unwrap().wait().unwrap();
        check("one-shot list");

        if device.capabilities().reusable_lists {
            let mut list = device.create_reusable_command_list().unwrap();
            pass(&mut list, &target, &r);
            let recorded = list.finish().unwrap();
            for _ in 0..2 {
                r.clear([0.0; 4]).unwrap();
                device.submit_recorded(&recorded).unwrap().wait().unwrap();
                check("recorded list");
            }
        }
        clean(&device);
    }
}

/// Three draws in one pass: the left quarter before any rate is set (a pass starts at 1x1), the
/// next quarter at 2x1, the right half at 2x2.
fn pass(list: &mut CommandList, target: &Texture, r: &Rasterizer) {
    let half = SIZE / 2;
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
    list.set_scissor(Rect { x: 0, y: 0, width: half / 2, height: SIZE }).unwrap();
    list.draw(r, 3, 1, 0, 0, &[]).unwrap();
    list.set_shading_rate(ShadingRate::R2x1).unwrap();
    list.set_scissor(Rect { x: half / 2, y: 0, width: half / 2, height: SIZE }).unwrap();
    list.draw(r, 3, 1, 0, 0, &[]).unwrap();
    list.set_shading_rate(ShadingRate::R2x2).unwrap();
    list.set_scissor(Rect { x: half, y: 0, width: half, height: SIZE }).unwrap();
    list.draw(r, 3, 1, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
}

/// The rates of an image whose left half of the targets is `left` and right half `right`.
fn halves(limits: &ShadingRateLimits, left: ShadingRate, right: ShadingRate) -> Vec<ShadingRate> {
    let (w, h) = limits.image_size(SIZE, SIZE).unwrap();
    (0..h).flat_map(|_| (0..w).map(move |x| if x < w / 2 { left } else { right })).collect()
}

#[test]
fn an_image_gives_each_half_its_rate() {
    for device in raster_devices() {
        let Some(limits) = device.shading_rate_limits().filter(|l| l.image) else {
            println!("{:?}: no shading rate images", device.backend());
            continue;
        };
        let backend = device.backend();
        let half = SIZE / 2;
        let target = target(&device);
        let r = pipeline(&device, &target);
        let image = device.create_shading_rate_image(SIZE, SIZE).unwrap();

        device.upload_shading_rates(&image, &halves(&limits, ShadingRate::R2x2, ShadingRate::R1x1)).unwrap();
        r.draw_shaded(Shading::Image(&image), 3, 1, 0, 0, &[]).unwrap();
        let p = pixels(&device, &target);
        assert!(shaded_at(&p, 0..half, ShadingRate::R2x2), "{backend:?}: coarse half");
        assert!(shaded_at(&p, half..SIZE, ShadingRate::R1x1), "{backend:?}: fine half");

        // 2x1 is not 1x2: the image's bytes mean the same widths and heights on every backend
        device.upload_shading_rates(&image, &halves(&limits, ShadingRate::R1x1, ShadingRate::R2x1)).unwrap();
        r.draw_shaded(Shading::Image(&image), 3, 1, 0, 0, &[]).unwrap();
        let p = pixels(&device, &target);
        assert!(shaded_at(&p, 0..half, ShadingRate::R1x1), "{backend:?}: fine half");
        assert!(shaded_at(&p, half..SIZE, ShadingRate::R2x1), "{backend:?}: 2x1 half");

        // in a pass, for every draw of it, and not after it
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        list.set_shading_rate_image(&image).unwrap();
        list.set_scissor(Rect { x: 0, y: 0, width: SIZE, height: half }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.set_scissor(Rect { x: 0, y: half, width: SIZE, height: half }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(pixels(&device, &target), p, "{backend:?}: in a pass");
        r.draw(3, 1, 0, 0, &[]).unwrap();
        assert!(shaded_at(&pixels(&device, &target), 0..SIZE, ShadingRate::R1x1), "{backend:?}: after the image");

        // written by a compute shader instead (every tile 2x2)
        let fill = "RWTexture2D<uint> image : register(u0);\n[numthreads(1, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) { image[id.xy] = 5; }";
        let (w, h) = limits.image_size(SIZE, SIZE).unwrap();
        device.create_compute(&shaders::hlsl(fill, "main", "cs_6_0"), ComputeDesc { uav: &[&image], ..Default::default() }).unwrap().dispatch(w, h, 1, &[]).unwrap();
        r.draw_shaded(Shading::Image(&image), 3, 1, 0, 0, &[]).unwrap();
        assert!(shaded_at(&pixels(&device, &target), 0..SIZE, ShadingRate::R2x2), "{backend:?}: written by a shader");
        clean(&device);
    }
}

/// A multisampled pass takes the rates its sample count has (`ShadingRateLimits::rates_at`), and
/// refuses the others: each coarse pixel one colour once resolved.
#[test]
fn multisampled_passes_take_the_rates_of_their_count() {
    for device in raster_devices() {
        let backend = device.backend();
        let Some(limits) = device.shading_rate_limits() else { continue };
        let Some(samples) = device.sample_counts(Format::R8G8B8A8_UNORM).into_iter().find(|n| *n == 4) else { continue };
        let ms = device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM).with_samples(samples)).unwrap();
        let out = target(&device);
        let (vs, ps) = (shaders::hlsl(SHADER, "vs", "vs_6_0"), shaders::hlsl(SHADER, "ps", "ps_6_0"));
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], cull: CullMode::None, samples, ..Default::default() }).unwrap();
        println!("{backend:?}: rates at {samples} samples {:#b} (one sample {:#b})", limits.rates_at(samples), limits.rates);
        assert_eq!(limits.rates_at(samples) & !limits.rates, 0, "{backend:?}: more rates multisampled than not");
        assert!(limits.supports_at(ShadingRate::R1x1, samples), "{backend:?}");
        for rate in ShadingRate::ALL {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            if !limits.supports_at(rate, samples) {
                assert!(matches!(list.set_shading_rate(rate), Err(Error::Unsupported(_))), "{backend:?}: {rate:?}");
                continue;
            }
            list.set_shading_rate(rate).unwrap();
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            list.resolve(&ms, &out).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            assert!(shaded_at(&pixels(&device, &out), 0..SIZE, rate), "{backend:?}: {rate:?} at {samples} samples");
        }
        clean(&device);
    }
}

/// The View's frame on a headset: a shading rate image over a 4-sample multiview pass, both
/// views shaded at the image's rates (one image for every view).
const VIEWS_SHADER: &str = r#"
struct Out { float4 pos : SV_Position; };
Out vs(uint id : SV_VertexID, uint view : SV_ViewID)
{
    Out o;
    o.pos = float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
    return o;
}
float4 ps(float4 pos : SV_Position, uint view : SV_ViewID) : SV_Target
{
    return float4(pos.xy / 64.0, 0, 1);
}
"#;

#[test]
fn an_image_shades_a_multisampled_multiview_pass() {
    for device in raster_devices() {
        let backend = device.backend();
        let Some(limits) = device.shading_rate_limits().filter(|l| l.image) else { continue };
        if device.capabilities().max_views < 2 || !device.sample_counts(Format::R8G8B8A8_UNORM).contains(&4) {
            continue;
        }
        let coarse = if limits.supports_at(ShadingRate::R2x2, 4) { ShadingRate::R2x2 } else { ShadingRate::R1x1 };
        let rgba = |samples| device.create_texture(TextureDesc::d2(SIZE, SIZE, Format::R8G8B8A8_UNORM).with_slices(2).with_samples(samples)).unwrap();
        let (ms, out) = (rgba(4), rgba(1));
        let (vs, ps) = (shaders::hlsl(VIEWS_SHADER, "vs", "vs_6_1"), shaders::hlsl(VIEWS_SHADER, "ps", "ps_6_1"));
        let r = device
            .create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], cull: CullMode::None, samples: 4, views: 2, ..Default::default() })
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let image = device.create_shading_rate_image(SIZE, SIZE).unwrap();
        device.upload_shading_rates(&image, &halves(&limits, coarse, ShadingRate::R1x1)).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &ms, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        list.set_shading_rate_image(&image).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        list.resolve(&ms, &out).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let half = SIZE / 2;
        for slice in 0..2 {
            let rb = device.create_buffer(BufferDesc { size: out.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            out.copy_to(&rb, &CopyRegion { src_slice: slice, ..Default::default() }).unwrap();
            let p: Vec<[u8; 2]> = rb.readback2d(out.row_pitch(), SIZE, SIZE, 4).unwrap().chunks(4).map(|p| [p[0], p[1]]).collect();
            assert!(shaded_at(&p, 0..half, coarse), "{backend:?}: view {slice}, coarse half");
            assert!(shaded_at(&p, half..SIZE, ShadingRate::R1x1), "{backend:?}: view {slice}, fine half");
        }
        println!("{backend:?}: both views shaded {coarse:?} and R1x1 at 4 samples");
        clean(&device);
    }
}

#[test]
fn misuse_is_refused() {
    for device in raster_devices() {
        let Some(limits) = device.shading_rate_limits() else { continue };
        let backend = device.backend();
        let target = target(&device);
        let r = pipeline(&device, &target);
        let colors = [ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }];
        let desc = RenderPassDesc { color: &colors, depth: None };
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));

        let mut list = device.create_command_list().unwrap();
        assert!(value(list.set_shading_rate(ShadingRate::R2x2)), "{backend:?}: outside a pass");
        list.begin_render(&desc).unwrap();
        if let Some(missing) = ShadingRate::ALL.into_iter().find(|r| !limits.supports(*r)) {
            assert!(matches!(list.set_shading_rate(missing), Err(Error::Unsupported(_))), "{backend:?}: {missing:?}");
        }
        if !limits.image {
            assert!(matches!(list.set_shading_rate_image(&target), Err(Error::Unsupported(_))), "{backend:?}");
            list.end_render().unwrap();
            continue;
        }
        let image = device.create_shading_rate_image(SIZE, SIZE).unwrap();
        let rates = halves(&limits, ShadingRate::R2x2, ShadingRate::R1x1);
        device.upload_shading_rates(&image, &rates).unwrap();
        assert!(value(device.upload_shading_rates(&image, &rates[1..])), "{backend:?}: too few rates");
        let plain = device.create_texture(TextureDesc::d2(image.info().width(), image.info().height(), SHADING_RATE_IMAGE_FORMAT)).unwrap();
        assert!(value(device.upload_shading_rates(&plain, &rates)), "{backend:?}: a plain texture");
        assert!(value(list.set_shading_rate_image(&plain)), "{backend:?}: a plain texture");
        let small = device.create_shading_rate_image(SIZE / 2, SIZE / 2).unwrap();
        if small.info().width() != image.info().width() {
            assert!(value(list.set_shading_rate_image(&small)), "{backend:?}: an image of other targets");
        }
        // after a rate, or a draw
        list.set_shading_rate(ShadingRate::R2x2).unwrap();
        assert!(value(list.set_shading_rate_image(&image)), "{backend:?}: after set_shading_rate");
        list.end_render().unwrap();
        list.begin_render(&desc).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        assert!(value(list.set_shading_rate_image(&image)), "{backend:?}: after a draw");
        list.end_render().unwrap();
        // once, and no rate with it
        list.begin_render(&desc).unwrap();
        list.set_shading_rate_image(&image).unwrap();
        assert!(value(list.set_shading_rate_image(&image)), "{backend:?}: twice");
        assert!(value(list.set_shading_rate(ShadingRate::R2x2)), "{backend:?}: a rate with an image");
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        // everything refused left the list usable
        device.submit(list).unwrap().wait().unwrap();
        let p = pixels(&device, &target);
        assert!(shaded_at(&p, 0..SIZE / 2, ShadingRate::R2x2) && shaded_at(&p, SIZE / 2..SIZE, ShadingRate::R1x1), "{backend:?}");
        assert!(matches!(device.create_shading_rate_image(0, SIZE), Err(Error::Value(_))), "{backend:?}");
        clean(&device);
    }
}
