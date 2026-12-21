//! Vertex buffers: pipelines whose vertex shader reads `@location` inputs through the GPU's
//! vertex fetch (`RasterizerDesc::vertex_buffers`, `CommandList::set_vertex_buffer`), per vertex
//! and per instance, and what binding and drawing them refuses.
use compushady::*;

/// Every device that can draw and has vertex buffers.
fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok() && d.capabilities().rasterizer)
        .collect()
}

/// Each vertex: a position (slot 0, per vertex); each instance: a shift and a colour (slot 1).
const SHADER: &str = r#"
struct Out { @builtin(position) pos: vec4<f32>, @location(0) colour: vec4<f32> };

@vertex
fn vs(@location(0) p: vec2<f32>, @location(3) shift: vec2<f32>, @location(5) colour: vec4<f32>) -> Out {
    var o: Out;
    o.pos = vec4<f32>(p + shift, 0.0, 1.0);
    o.colour = colour;
    return o;
}

@fragment
fn ps(i: Out) -> @location(0) vec4<f32> {
    return i.colour;
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const SIZE: u32 = 16;
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// Bytes before the vertices in their buffer (bound at this offset).
const LEAD: u64 = 16;

const POSITIONS: [VertexAttribute; 1] = [VertexAttribute { location: 0, format: AttributeFormat::Float32x2, offset: 0 }];
const INSTANCES: [VertexAttribute; 2] =
    [VertexAttribute { location: 3, format: AttributeFormat::Float32x2, offset: 0 }, VertexAttribute { location: 5, format: AttributeFormat::Unorm8x4, offset: 8 }];

fn layouts() -> [VertexBufferLayout<'static>; 2] {
    [VertexBufferLayout { stride: 8, per_instance: false, attributes: &POSITIONS }, VertexBufferLayout { stride: 12, per_instance: true, attributes: &INSTANCES }]
}

fn raster(device: &Device) -> Result<Rasterizer> {
    let layouts = layouts();
    device.create_rasterizer(
        &shaders::wgsl(SHADER, "vs"),
        &shaders::wgsl(SHADER, "ps"),
        RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, vertex_buffers: &layouts, ..Default::default() },
    )
}

fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    let b = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    b.upload(bytes, 0).unwrap();
    b
}

/// The left half of the target as two triangles, after `LEAD` bytes.
fn vertex_bytes() -> Vec<u8> {
    let quad: [[f32; 2]; 6] = [[-1.0, -1.0], [0.0, -1.0], [-1.0, 1.0], [-1.0, 1.0], [0.0, -1.0], [0.0, 1.0]];
    let mut bytes = vec![0xee; LEAD as usize];
    bytes.extend(quad.iter().flatten().flat_map(|f| f.to_le_bytes()));
    bytes
}

/// Instance 0 where it is, red; instance 1 shifted onto the right half, green.
fn instance_bytes() -> Vec<u8> {
    let mut bytes = Vec::new();
    for (shift, colour) in [([0.0f32, 0.0], [255u8, 0, 0, 255]), ([1.0, 0.0], [0, 255, 0, 255])] {
        bytes.extend(shift.iter().flat_map(|f| f.to_le_bytes()));
        bytes.extend(colour);
    }
    bytes
}

fn pixels(device: &Device, t: &Texture) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(t.row_pitch(), SIZE, SIZE, 4).unwrap().chunks_exact(4).map(|p| p.try_into().unwrap()).collect()
}

/// Red on the left half, green on the right.
fn expected() -> Vec<[u8; 4]> {
    (0..SIZE * SIZE).map(|i| if i % SIZE < SIZE / 2 { [255, 0, 0, 255] } else { [0, 255, 0, 255] }).collect()
}

fn record(list: &mut CommandList, r: &Rasterizer, target: &Texture, vertices: &Buffer, instances: &Buffer) {
    list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(target, Load::Clear(BLACK), true)], depth: None }).unwrap();
    list.set_vertex_buffer(0, vertices, LEAD).unwrap();
    list.set_vertex_buffer(1, instances, 0).unwrap();
    list.draw(r, 6, 2, 0, 0, &[]).unwrap();
    list.end_render().unwrap();
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

#[test]
fn vertices_and_instances_come_from_their_buffers() {
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().vertex_buffers {
            assert!(matches!(raster(&device), Err(Error::Unsupported(_))), "{backend:?}: a pipeline with vertex buffers where there are none");
            continue;
        }
        let r = raster(&device).unwrap();
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();

        // From upload buffers.
        let (vertices, instances) = (upload(&device, &vertex_bytes()), upload(&device, &instance_bytes()));
        let mut list = device.create_command_list().unwrap();
        record(&mut list, &r, &target, &vertices, &instances);
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(pixels(&device, &target), expected(), "{backend:?}: upload buffers");

        // From video memory, copied there in the same list: the copy is ordered before the
        // vertex fetch.
        let gpu = |src: &Buffer| device.create_buffer(BufferDesc { size: src.size(), ..Default::default() }).unwrap();
        let (gv, gi) = (gpu(&vertices), gpu(&instances));
        let mut list = device.create_command_list().unwrap();
        list.copy(&vertices, &gv, &CopyRegion::default()).unwrap();
        list.copy(&instances, &gi, &CopyRegion::default()).unwrap();
        record(&mut list, &r, &target, &gv, &gi);
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(pixels(&device, &target), expected(), "{backend:?}: copied buffers");

        // A reusable list, twice.
        let mut list = device.create_reusable_command_list().unwrap();
        record(&mut list, &r, &target, &gv, &gi);
        let list = list.finish().unwrap();
        for round in 0..2 {
            device.submit_recorded(&list).unwrap().wait().unwrap();
            assert_eq!(pixels(&device, &target), expected(), "{backend:?}: reusable, round {round}");
        }

        // Indexed: the same two triangles through an index buffer.
        let indices = upload(&device, &[0u16, 1, 2, 3, 4, 5].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear(BLACK), true)], depth: None }).unwrap();
        list.set_vertex_buffer(0, &vertices, LEAD).unwrap();
        list.set_vertex_buffer(1, &instances, 0).unwrap();
        list.set_index_buffer(&indices, 0, IndexFormat::U16).unwrap();
        list.draw_indexed(&r, 6, 2, 0, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(pixels(&device, &target), expected(), "{backend:?}: indexed");
    }
}

#[test]
fn binding_and_drawing_refuse_what_they_cannot_read() {
    for device in devices().into_iter().filter(|d| d.capabilities().vertex_buffers) {
        let backend = device.backend();
        let r = raster(&device).unwrap();
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        let (vertices, instances) = (upload(&device, &vertex_bytes()), upload(&device, &instance_bytes()));
        let readback = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        assert!(list.set_vertex_buffer(0, &vertices, 0).is_err(), "{backend:?}: outside a pass");
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear(BLACK), true)], depth: None }).unwrap();
        assert!(value(list.set_vertex_buffer(0, &vertices, 2)), "{backend:?}: an unaligned offset");
        assert!(value(list.set_vertex_buffer(0, &vertices, vertices.size())), "{backend:?}: an offset at the end");
        assert!(value(list.set_vertex_buffer(16, &vertices, 0)), "{backend:?}: slot 16");
        assert!(value(list.set_vertex_buffer(0, &readback, 0)), "{backend:?}: a readback buffer");
        assert!(value(list.set_vertex_buffer(0, &target, 0)), "{backend:?}: a texture");
        list.set_vertex_buffer(0, &vertices, LEAD).unwrap();
        assert!(value(list.draw(&r, 6, 2, 0, 0, &[])), "{backend:?}: slot 1 unbound");
        list.set_vertex_buffer(1, &instances, 0).unwrap();
        assert!(value(list.draw(&r, 7, 2, 0, 0, &[])), "{backend:?}: a vertex past the end");
        assert!(value(list.draw(&r, 6, 3, 0, 0, &[])), "{backend:?}: an instance past the end");
        assert!(value(list.draw(&r, 6, 1, 0, 2, &[])), "{backend:?}: a first instance past the end");
        list.draw(&r, 6, 1, 0, 1, &[]).unwrap();
        list.draw(&r, 0, 0, 100, 100, &[]).unwrap();
        list.end_render().unwrap();
        // A new pass starts with nothing bound.
        list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Load, true)], depth: None }).unwrap();
        assert!(value(list.draw(&r, 6, 2, 0, 0, &[])), "{backend:?}: bindings of an earlier pass");
        list.end_render().unwrap();
    }
}

#[test]
fn layouts_are_checked() {
    for device in devices().into_iter().filter(|d| d.capabilities().vertex_buffers) {
        let backend = device.backend();
        let (vs, ps) = (shaders::wgsl(SHADER, "vs"), shaders::wgsl(SHADER, "ps"));
        let make = |layouts: &[VertexBufferLayout<'_>]| device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], vertex_buffers: layouts, ..Default::default() });
        let attr = |location, format, offset| VertexAttribute { location, format, offset };
        let one = [attr(0, AttributeFormat::Float32x2, 0)];
        let two = [attr(3, AttributeFormat::Float32x2, 0), attr(5, AttributeFormat::Unorm8x4, 8)];
        let ok = [VertexBufferLayout { stride: 8, per_instance: false, attributes: &one }, VertexBufferLayout { stride: 12, per_instance: true, attributes: &two }];
        assert!(make(&ok).is_ok(), "{backend:?}");
        let with = |stride: u32, attributes: &[VertexAttribute]| {
            let attributes = attributes.to_vec();
            let layouts = [VertexBufferLayout { stride: 8, per_instance: false, attributes: &one }, VertexBufferLayout { stride, per_instance: true, attributes: &attributes }];
            make(&layouts)
        };
        assert!(value(with(10, &two)), "{backend:?}: a stride not a multiple of 4");
        assert!(value(with(4096, &two)), "{backend:?}: a stride over 2048");
        assert!(value(with(8, &two)), "{backend:?}: an attribute past the stride");
        assert!(value(with(12, &[attr(3, AttributeFormat::Float32x2, 2), attr(5, AttributeFormat::Unorm8x4, 8)])), "{backend:?}: an unaligned offset");
        assert!(value(with(12, &[attr(0, AttributeFormat::Float32x2, 0), attr(5, AttributeFormat::Unorm8x4, 8)])), "{backend:?}: a location twice");
        assert!(value(with(12, &[attr(32, AttributeFormat::Float32x2, 0), attr(5, AttributeFormat::Unorm8x4, 8)])), "{backend:?}: location 32");
        // Baked targets draw outside passes, where nothing binds vertex buffers.
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        assert!(value(device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], vertex_buffers: &ok, ..Default::default() })), "{backend:?}: baked targets");
    }
}

/// HLSL names its inputs by semantic: they take the locations 0, 1, 2 in their order, system
/// values left out, on every backend.
#[cfg(feature = "dxc")]
#[test]
fn hlsl_inputs_are_numbered_in_order() {
    const HLSL: &str = r#"
struct In { float2 pos : POSITION; uint id : SV_InstanceID; float2 shift : TEXCOORD1; float4 colour : COLOR0; };
struct Out { float4 pos : SV_Position; float4 colour : COLOR0; };
Out vs(In i) { Out o; o.pos = float4(i.pos + i.shift, 0, 1); o.colour = i.id < 2 ? i.colour : 0; return o; }
float4 ps(Out i) : SV_Target0 { return i.colour; }
"#;
    for device in devices().into_iter().filter(|d| d.capabilities().vertex_buffers) {
        let backend = device.backend();
        if !matches!(backend, BackendKind::Vulkan | BackendKind::D3D12 | BackendKind::Metal) {
            continue;
        }
        let instances = [VertexAttribute { location: 1, ..INSTANCES[0] }, VertexAttribute { location: 2, ..INSTANCES[1] }];
        let layouts = [layouts()[0], VertexBufferLayout { stride: 12, per_instance: true, attributes: &instances }];
        let make = |layouts: &[VertexBufferLayout<'_>]| {
            device.create_rasterizer(
                &shaders::hlsl(HLSL, "vs", "vs_6_0"),
                &shaders::hlsl(HLSL, "ps", "ps_6_0"),
                RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, vertex_buffers: layouts, ..Default::default() },
            )
        };
        let r = make(&layouts).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        let (vertices, instances) = (upload(&device, &vertex_bytes()), upload(&device, &instance_bytes()));
        let mut list = device.create_command_list().unwrap();
        record(&mut list, &r, &target, &vertices, &instances);
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(pixels(&device, &target), expected(), "{backend:?}");
        if backend == BackendKind::D3D12 {
            let e = make(&layouts[..1]).err().expect("inputs no vertex buffer has").to_string();
            assert!(e.contains("location 1"), "{e}");
        }
    }
}

/// Two pipelines read one binding with their own strides, a stride of 0 giving every vertex the
/// same bytes.
#[test]
fn a_pipeline_reads_with_its_own_strides() {
    for device in devices().into_iter().filter(|d| d.capabilities().vertex_buffers) {
        let backend = device.backend();
        let make = |stride: u32| {
            let layouts = [layouts()[0], VertexBufferLayout { stride, per_instance: true, attributes: &INSTANCES }];
            let desc = RasterizerDesc { rtv_formats: &[RGBA], cull: CullMode::None, vertex_buffers: &layouts, ..Default::default() };
            device.create_rasterizer(&shaders::wgsl(SHADER, "vs"), &shaders::wgsl(SHADER, "ps"), desc).unwrap_or_else(|e| panic!("{backend:?}: stride {stride}: {e}"))
        };
        let (each, same) = (make(12), make(0));
        let target = device.create_texture(TextureDesc::d2(SIZE, SIZE, RGBA)).unwrap();
        let (vertices, instances) = (upload(&device, &vertex_bytes()), upload(&device, &instance_bytes()));
        let blue = upload(&device, &[0.0f32.to_le_bytes(), 0.0f32.to_le_bytes(), [0, 0, 255, 255]].concat());
        // `each` covers both halves; `same` draws its two instances over the left one.
        let draw = |first: &Rasterizer, second: &Rasterizer| {
            let mut list = device.create_command_list().unwrap();
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&target, Load::Clear(BLACK), true)], depth: None }).unwrap();
            list.set_vertex_buffer(0, &vertices, LEAD).unwrap();
            list.set_vertex_buffer(1, &instances, 0).unwrap();
            list.draw(first, 6, 2, 0, 0, &[]).unwrap();
            list.draw(second, 6, 2, 0, 0, &[]).unwrap();
            list.set_vertex_buffer(1, &blue, 0).unwrap();
            list.draw(&same, 6, 2, 0, 0, &[]).unwrap();
            list.end_render().unwrap();
            device.submit(list).unwrap().wait().unwrap();
            pixels(&device, &target)
        };
        let halves = |left: [u8; 4], right: [u8; 4]| (0..SIZE * SIZE).map(|i| if i % SIZE < SIZE / 2 { left } else { right }).collect::<Vec<_>>();
        let (blue_px, green, black) = ([0, 0, 255, 255], [0, 255, 0, 255], [0, 0, 0, 255]);
        assert_eq!(draw(&same, &each), halves(blue_px, green), "{backend:?}: stride 0, then 12");
        assert_eq!(draw(&each, &same), halves(blue_px, green), "{backend:?}: stride 12, then 0");
        assert_eq!(draw(&same, &same), halves(blue_px, black), "{backend:?}: stride 0 alone");
    }
}
