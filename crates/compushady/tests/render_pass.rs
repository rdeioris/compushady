//! Render passes, raster state and index buffers
//! (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §7).
mod debug_common;
use compushady::*;

/// Every backend with command lists (debug devices with `COMPUSHADY_TEST_DEBUG=1`).
fn list_devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// The devices that can draw.
fn devices() -> Vec<Device> {
    list_devices().into_iter().filter(|d| d.capabilities().rasterizer).collect()
}

/// Vertices from `t0` by `SV_VertexID`; each instance moves right by `push.dx`, each draw
/// right by `push.shift` and forward by `push.dz`. `ps` outputs `push.color`; `ps_dual` outputs
/// `color` and `color1` for dual-source blending; `vs_point` also writes a point size of 1
/// (Vulkan and Metal need it).
const SHADER: &str = r#"
struct Push { float4 color; float4 color1; float dx; float dz; float shift; float pad; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<float4> verts : register(t0);

float4 vs(uint id : SV_VertexID, uint inst : SV_InstanceID) : SV_Position
{
    float4 v = verts[id];
    return float4(v.x + inst * push.dx + push.shift, v.y, v.z + push.dz, 1);
}

struct PointOut { float4 pos : SV_Position; [[vk::builtin("PointSize")]] float size : PSIZE; };
PointOut vs_point(uint id : SV_VertexID)
{
    PointOut o;
    o.pos = float4(verts[id].xyz, 1);
    o.size = 1;
    return o;
}

float4 ps() : SV_Target0
{
    return push.color;
}

struct Dual { [[vk::location(0)]] float4 c0 : SV_Target0; [[vk::location(0)]] [[vk::index(1)]] float4 c1 : SV_Target1; };
Dual ps_dual()
{
    Dual o;
    o.c0 = push.color;
    o.c1 = push.color1;
    return o;
}
"#;

/// Every pixel shader invocation increments u0[0].
const COUNTER: &str = r#"
RWStructuredBuffer<uint> counter : register(u0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target0
{
    InterlockedAdd(counter[0], 1);
    return 1;
}
"#;

const RGBA: Format = Format::R8G8B8A8_UNORM;
const D32: Format = Format::D32_FLOAT;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
/// Moves the left triangle onto the right half (pixel (13, 8)): a `shift`, or a `dx` per instance.
const RIGHT: f32 = 1.1;

/// Left triangle, clockwise (front facing by default); covers pixel (2, 8) of a 16x16 target, not (13, 8).
const L: [[f32; 4]; 3] = [[-1.0, -1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0], [-0.1, 0.0, 0.0, 1.0]];
/// The same triangle, counter-clockwise.
const L_CCW: [[f32; 4]; 3] = [[-0.1, 0.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0], [-1.0, -1.0, 0.0, 1.0]];
/// Right triangle (the mirror of `L`), clockwise; covers pixel (13, 8).
const R: [[f32; 4]; 3] = [[0.1, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0]];
/// Covers the whole target.
const FULL: [[f32; 4]; 3] = [[-1.0, -1.0, 0.0, 1.0], [-1.0, 3.0, 0.0, 1.0], [3.0, -1.0, 0.0, 1.0]];

/// Push constants of `SHADER`: colours, the per-instance `dx`, the per-draw `dz` and `shift`.
fn push(color: [f32; 4], color1: [f32; 4], dx: f32, dz: f32, shift: f32) -> Vec<u8> {
    color.iter().chain(color1.iter()).chain([dx, dz, shift, 0.0].iter()).flat_map(|f| f.to_le_bytes()).collect()
}

fn solid(color: [f32; 4]) -> Vec<u8> {
    push(color, BLACK, 0.0, 0.0, 0.0)
}

fn gpu_bytes(device: &Device, bytes: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn verts(device: &Device, v: &[[f32; 4]]) -> Buffer {
    let bytes: Vec<u8> = v.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    gpu_bytes(device, &bytes, 16)
}

fn u32s(device: &Device, v: &[u32]) -> Buffer {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    gpu_bytes(device, &bytes, 4)
}

fn target(device: &Device) -> Texture {
    device.create_texture(TextureDesc::d2(16, 16, RGBA)).unwrap()
}

fn depth(device: &Device) -> Texture {
    device.create_texture(TextureDesc::d2(16, 16, D32)).unwrap()
}

fn pixel(device: &Device, target: &Texture, x: u32, y: u32) -> [u8; 4] {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    let w = target.info().width();
    let all = rb.readback2d(target.row_pitch(), w, target.info().height(), 4).unwrap();
    all[((y * w + x) * 4) as usize..][..4].try_into().unwrap()
}

fn close(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 1)
}

/// Pipeline state for `raster`; empty/None fields keep the defaults.
#[derive(Default, Clone, Copy)]
struct St<'a> {
    vs: Option<&'a str>,
    ps: Option<&'a str>,
    colors: Option<&'a [Format]>,
    depth: Option<Format>,
    blend: &'a [BlendState],
    depth_state: Option<DepthState>,
    cull: Option<CullMode>,
    topology: Option<Topology>,
}

/// A formats-only pipeline (default: one RGBA colour target, no depth) over `SHADER`, reading `verts`.
/// `None` where the backend does not support it yet (the test then skips that backend).
fn raster(device: &Device, verts: &Buffer, s: St<'_>) -> Option<Rasterizer> {
    let vs = shaders::hlsl(SHADER, s.vs.unwrap_or("vs"), "vs_6_0");
    let ps = shaders::hlsl(SHADER, s.ps.unwrap_or("ps"), "ps_6_0");
    let desc = RasterizerDesc {
        rtv_formats: s.colors.unwrap_or(&[RGBA]),
        dsv_format: s.depth,
        blend: s.blend,
        depth: s.depth_state.unwrap_or_default(),
        cull: s.cull.unwrap_or_default(),
        topology: s.topology.unwrap_or_default(),
        srv: &[verts],
        push_size: 48,
        ..Default::default()
    };
    match device.create_rasterizer(&vs, &ps, desc) {
        Err(Error::Unsupported(_)) => None,
        other => Some(other.unwrap()),
    }
}

fn color(view: &Texture, load: Load<[f32; 4]>) -> ColorTarget<'_> {
    ColorTarget { view, load, store: true, resolve: None }
}

/// Open a pass on one colour target.
fn begin(list: &mut CommandList, t: &Texture, load: Load<[f32; 4]>) {
    list.begin_render(&RenderPassDesc { color: &[color(t, load)], depth: None }).unwrap();
}

/// Open a pass on one colour target (cleared to black) and a depth target.
fn begin_depth(list: &mut CommandList, t: &Texture, d: &Texture, depth_load: Load<f32>) {
    list.begin_render(&RenderPassDesc { color: &[color(t, Load::Clear(BLACK))], depth: Some(DepthTarget { view: d, load: depth_load, store: true, stencil: Load::DontCare, resolve: None }) }).unwrap();
}

fn submit(device: &Device, list: CommandList) {
    device.submit(list).unwrap().wait().unwrap();
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

/// The pass rules the core checks before anything reaches a backend: they hold on every
/// backend, whether it implements render passes or not (the lists are dropped unsubmitted).
#[test]
fn pass_rules() {
    for device in list_devices() {
        if !device.capabilities().rasterizer {
            let mut list = device.create_command_list().unwrap();
            let t = target(&device);
            assert!(matches!(list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None }), Err(Error::Unsupported(_))));
            continue;
        }
        let backend = device.backend();
        let t = target(&device);
        let small = device.create_texture(TextureDesc::d2(8, 8, RGBA)).unwrap();
        let d = depth(&device);
        let (a, b) = (u32s(&device, &[0; 4]), u32s(&device, &[0; 4]));

        let mut list = device.create_command_list().unwrap();
        assert!(value(list.end_render()), "{backend:?}: end_render without a pass");
        assert!(value(list.set_scissor(Rect { x: 0, y: 0, width: 1, height: 1 })), "{backend:?}: scissor outside a pass");
        assert!(value(list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 })), "{backend:?}: viewport outside a pass");
        assert!(value(list.set_blend_constant(RED)), "{backend:?}: blend constant outside a pass");
        assert!(value(list.set_index_buffer(&a, 0, IndexFormat::U32)), "{backend:?}: index buffer outside a pass");
        assert!(value(list.begin_render(&RenderPassDesc::default())), "{backend:?}: no target");
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load), color(&small, Load::Load)], depth: None })), "{backend:?}: two sizes");
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&d, Load::Load)], depth: None })), "{backend:?}: depth as colour");
        assert!(value(list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Load, store: true, stencil: Load::DontCare, resolve: None }) })), "{backend:?}: colour as depth");
        for bad in [1.5, -0.5, f32::NAN] {
            assert!(value(list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &d, load: Load::Clear(bad), store: true, stencil: Load::DontCare, resolve: None }) })), "{backend:?}: depth clear {bad}");
        }
        let mips = device.create_texture(TextureDesc { mips: 2, ..TextureDesc::d2(16, 16, RGBA) }).unwrap();
        match mips.mip_view(1) {
            Ok(mip1) => {
                // A mip view has its level's size.
                assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&mip1, Load::Load), color(&t, Load::Load)], depth: None })), "{backend:?}: mip 1 is 8 x 8");
                let mut other = device.create_command_list().unwrap();
                other.begin_render(&RenderPassDesc { color: &[color(&mip1, Load::Load), color(&small, Load::Load)], depth: None }).unwrap();
            }
            Err(e) => println!("{backend:?}: mip views skipped ({e:?})"),
        }
        let array = device.create_texture(TextureDesc { slices: 2, ..TextureDesc::d2(16, 16, RGBA) }).unwrap();
        // An array is a multiview pass, one view per slice (tests/multiview.rs), where the device has views.
        let views = device.create_command_list().unwrap().begin_render(&RenderPassDesc { color: &[color(&array, Load::Load)], depth: None });
        assert!(if device.capabilities().max_views >= 2 { views.is_ok() } else { matches!(views, Err(Error::Unsupported(_))) }, "{backend:?}: an array target");
        // 3D textures are never targets, in a pass or baked (wgpu passes no depth slice).
        let volume = device.create_texture(TextureDesc::d3(16, 16, 2, RGBA)).unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&volume, Load::Load)], depth: None })), "{backend:?}: a 3D target");
        if shaders::dxc::available() {
            let (vs, ps) = (shaders::hlsl(SHADER, "vs", "vs_6_0"), shaders::hlsl(SHADER, "ps", "ps_6_0"));
            assert!(value(device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&volume], srv: &[&a], push_size: 48, ..Default::default() })), "{backend:?}: a baked 3D target");
            // 1D textures neither.
            let line = device.create_texture(TextureDesc::d1(16, RGBA)).unwrap();
            assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&line, Load::Load)], depth: None })), "{backend:?}: a 1D target");
            assert!(value(device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&line], srv: &[&a], push_size: 48, ..Default::default() })), "{backend:?}: a baked 1D target");
        }
        if device.capabilities().sparse {
            // Sparse textures are never attachments.
            let sparse = device.create_texture(TextureDesc { sparse: true, ..TextureDesc::d2(256, 256, RGBA) }).unwrap();
            assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&sparse, Load::Load)], depth: None })), "{backend:?}: a sparse target");
        } else {
            println!("{backend:?}: sparse targets skipped (no sparse resources)");
        }

        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: Some(DepthTarget { view: &d, load: Load::Clear(1.0), store: true, stencil: Load::DontCare, resolve: None }) }).unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None })), "{backend:?}: nested pass");
        assert!(value(list.copy(&a, &b, &CopyRegion::default())), "{backend:?}: copy in a pass");
        assert!(value(list.barrier(&[&a])), "{backend:?}: barrier in a pass");
        assert!(value(list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.8, max_depth: 0.2 })), "{backend:?}: depth range");
        assert!(value(list.set_scissor(Rect { x: 8, y: 0, width: 9, height: 1 })), "{backend:?}: scissor too large");
        assert!(value(list.set_index_buffer(&a, 2, IndexFormat::U32)), "{backend:?}: unaligned index offset");
        assert!(value(list.set_index_buffer(&t, 0, IndexFormat::U32)), "{backend:?}: a texture as index buffer");
        assert!(value(list.set_index_buffer(&a, 16, IndexFormat::U32)), "{backend:?}: index offset at the end of the buffer");
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        assert!(value(list.set_index_buffer(&rb, 0, IndexFormat::U32)), "{backend:?}: a readback buffer as index buffer");
        list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.set_scissor(Rect { x: 8, y: 8, width: 8, height: 8 }).unwrap();
        list.set_blend_constant(RED).unwrap();
        list.set_index_buffer(&a, 4, IndexFormat::U16).unwrap();
        if shaders::dxc::available() {
            let cs = shaders::hlsl("RWStructuredBuffer<uint> b : register(u0); [numthreads(1,1,1)] void main() { b[0] = 1; }", "main", "cs_6_0");
            let compute = device.create_compute(&cs, ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
            assert!(value(list.dispatch(&compute, 1, 1, 1, &[])), "{backend:?}: dispatch in a pass");
            {
                // A pipeline with baked targets: its formats (RGBA, no depth) are not the pass's.
                let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
                let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
                match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&small], srv: &[&a], push_size: 48, ..Default::default() }) {
                    Err(Error::Unsupported(e)) => println!("{backend:?}: format mismatch skipped ({e})"),
                    r => {
                        let r = r.unwrap();
                        assert!(value(list.draw(&r, 3, 1, 0, 0, &solid(RED))), "{backend:?}: format mismatch");
                        assert!(value(list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED))), "{backend:?}: format mismatch, indexed");
                    }
                }
            }
        } else {
            println!("{backend:?}: shader checks skipped (no DXC)");
        }
        assert!(value(device.submit(list)), "{backend:?}: submit with an open pass");
    }
}

#[test]
fn errors() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let t = target(&device);
        let float_target = device.create_texture(TextureDesc::d2(16, 16, Format::R32_FLOAT)).unwrap();

        // Rule 3: formats must match.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&float_target, Load::Load)], depth: None }).unwrap();
        assert!(matches!(list.draw(&r, 3, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: format mismatch");

        // Rule 4: a formats-only pipeline cannot draw outside a pass.
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.draw(&r, 3, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: draw outside a pass, no baked targets");

        // Indexed draws need an index buffer of the pass, and indices within it.
        begin(&mut list, &t, Load::Clear(BLACK));
        assert!(matches!(list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: draw_indexed without an index buffer");
        let ib = u32s(&device, &[0, 1, 2]);
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        assert!(matches!(list.draw_indexed(&r, 3, 1, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: indices past the end");
        list.end_render().unwrap();
        submit(&device, list);

        // §4: a UAV hazard between two draws of one pass.
        let counter = u32s(&device, &[0]);
        let cvs = shaders::hlsl(COUNTER, "vs", "vs_6_0");
        let cps = shaders::hlsl(COUNTER, "ps", "ps_6_0");
        let c = device.create_rasterizer(&cvs, &cps, RasterizerDesc { rtv_formats: &[RGBA], uav: &[&counter], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.draw(&c, 3, 1, 0, 0, &[]).unwrap();
        assert!(matches!(list.draw(&c, 3, 1, 0, 0, &[]), Err(Error::Value(_))), "{backend:?}: UAV hazard in a pass");
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 8, 8), [255, 255, 255, 255], "{backend:?}: the first draw still ran");
    }
}

#[test]
fn several_draws_in_one_pass() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let t = target(&device);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.draw(&r, 3, 2, 0, 0, &push(BLUE, BLACK, RIGHT, 0.0, 0.0)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 255, 255], "{backend:?}: last draw on the left wins");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 255, 255], "{backend:?}: second instance on the right");
        assert_eq!(pixel(&device, &t, 8, 1), [0, 0, 0, 0], "{backend:?}: background");
    }
}

/// A rebind between two draws of one pass: each draw reads the vertex buffer bound when it
/// was recorded.
#[test]
fn rebind_between_draws_in_a_pass() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let (left, right) = (verts(&device, &L), verts(&device, &R));
        let Some(r) = raster(&device, &left, St::default()) else { continue };
        let t = target(&device);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        r.bind_srv(0, &right).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: first draw, left vertices");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 255, 0, 255], "{backend:?}: second draw, right vertices");
        assert_eq!(pixel(&device, &t, 8, 1), [0, 0, 0, 0], "{backend:?}: background");
    }
}

#[test]
fn load_and_store() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let t = target(&device);
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        begin(&mut list, &t, Load::Load);
        list.draw(&r, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.0, RIGHT)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: Load kept the first pass");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 255, 0, 255], "{backend:?}: second pass drew");
        // An empty pass that only clears.
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &t, Load::Clear(BLUE));
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 255, 255], "{backend:?}: Clear replaced the contents");
        // store: false then a readback is undefined: only check it runs.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &t, load: Load::DontCare, store: false, resolve: None }], depth: None }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
    }
}

#[test]
fn same_pipeline_two_targets() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let (a, b) = (target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &a, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        begin(&mut list, &b, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &a, 2, 8), [255, 0, 0, 255], "{backend:?}: first target");
        assert_eq!(pixel(&device, &b, 2, 8), [0, 255, 0, 255], "{backend:?}: second target");
    }
}

/// Draw `p` over a target cleared to `dst` with one blend state; the pixel at (8, 8).
fn blended(device: &Device, v: &Buffer, blend: BlendState, ps: &str, dst: [f32; 4], p: &[u8], constant: Option<[f32; 4]>) -> Option<[u8; 4]> {
    let r = raster(device, v, St { ps: Some(ps), blend: &[blend], ..Default::default() })?;
    let t = target(device);
    let mut list = device.create_command_list().unwrap();
    begin(&mut list, &t, Load::Clear(dst));
    if let Some(c) = constant {
        list.set_blend_constant(c).unwrap();
    }
    list.draw(&r, 3, 1, 0, 0, p).unwrap();
    list.end_render().unwrap();
    submit(device, list);
    Some(pixel(device, &t, 8, 8))
}

#[test]
fn blending() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &FULL);
        if raster(&device, &v, St::default()).is_none() {
            continue;
        }
        let one_one = |op| BlendComponent { src: BlendFactor::One, dst: BlendFactor::One, op };
        let dst = [0.2, 0.4, 0.6, 1.0];
        let src = solid([0.4, 0.2, 0.2, 0.0]);
        for (op, expected) in [
            (BlendOp::Add, [153, 153, 204, 255]),
            (BlendOp::Subtract, [51, 0, 0, 0]),
            (BlendOp::ReverseSubtract, [0, 51, 102, 255]),
            (BlendOp::Min, [51, 51, 51, 0]),
            (BlendOp::Max, [102, 102, 153, 255]),
        ] {
            let b = BlendState { color: one_one(op), alpha: one_one(op), ..Default::default() };
            let got = blended(&device, &v, b, "ps", dst, &src, None).unwrap();
            assert!(close(got, expected), "{backend:?}: {op:?} gave {got:?}, expected {expected:?}");
        }
        if backend == BackendKind::Wgpu {
            // WebGPU allows Min and Max with One/One factors only.
            let min = BlendComponent { src: BlendFactor::SrcAlpha, dst: BlendFactor::One, op: BlendOp::Min };
            let b = BlendState { color: min, alpha: min, ..Default::default() };
            assert!(raster(&device, &v, St { blend: &[b], ..Default::default() }).is_none(), "{backend:?}: Min with a SrcAlpha factor");
        }
        let over = BlendState { color: BlendComponent { src: BlendFactor::SrcAlpha, dst: BlendFactor::OneMinusSrcAlpha, op: BlendOp::Add }, ..Default::default() };
        let got = blended(&device, &v, over, "ps", BLUE, &solid([1.0, 0.0, 0.0, 0.25]), None).unwrap();
        assert!(close(got, [64, 0, 191, 64]), "{backend:?}: alpha blending gave {got:?}");
        let constant = BlendState { color: BlendComponent { src: BlendFactor::Constant, dst: BlendFactor::Zero, op: BlendOp::Add }, ..Default::default() };
        let got = blended(&device, &v, constant, "ps", BLACK, &solid([1.0, 1.0, 1.0, 1.0]), Some([0.2, 0.4, 0.6, 1.0])).unwrap();
        assert!(close(got, [51, 102, 153, 255]), "{backend:?}: blend constant gave {got:?}");
        let red_only = BlendState { write_mask: ColorWrites::R, ..Default::default() };
        let got = blended(&device, &v, red_only, "ps", BLACK, &solid([1.0, 1.0, 1.0, 1.0]), None).unwrap();
        assert_eq!(got, [255, 0, 0, 0], "{backend:?}: write mask");
        if device.capabilities().dual_source_blending {
            let dual = BlendState { color: BlendComponent { src: BlendFactor::Src1, dst: BlendFactor::OneMinusSrc1, op: BlendOp::Add }, ..Default::default() };
            let got = blended(&device, &v, dual, "ps_dual", BLACK, &push([1.0, 1.0, 1.0, 1.0], [0.2, 0.4, 0.6, 1.0], 0.0, 0.0, 0.0), None).unwrap();
            assert!(close(got, [51, 102, 153, 255]), "{backend:?}: dual-source blending gave {got:?}");
        } else {
            println!("{backend:?}: dual-source blending skipped (not supported)");
        }
    }
}

#[test]
fn depth_state() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let ds = |compare, write| DepthState { compare, write, ..Default::default() };
        let make = |d: DepthState| raster(&device, &v, St { depth: Some(D32), depth_state: Some(d), ..Default::default() });
        let Some(greater) = make(ds(CompareOp::GreaterEqual, true)) else { continue };
        // Reverse-Z: clear to 0, nearer (bigger) wins.
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(0.0));
        list.draw(&greater, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.3, 0.0)).unwrap();
        list.draw(&greater, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.2, 0.0)).unwrap();
        list.draw(&greater, 3, 1, 0, 0, &push(BLUE, BLACK, 0.0, 0.7, RIGHT)).unwrap();
        list.draw(&greater, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5, RIGHT)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: reverse-Z rejected the farther draw");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 255, 255], "{backend:?}: reverse-Z kept the nearer draw");
        // Equal after a depth pre-pass.
        let less = make(ds(CompareOp::Less, true)).unwrap();
        let equal = make(ds(CompareOp::Equal, false)).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&less, 3, 1, 0, 0, &push(BLACK, BLACK, 0.0, 0.5, 0.0)).unwrap();
        list.draw(&equal, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.5, 0.0)).unwrap();
        list.draw(&equal, 3, 1, 0, 0, &push(BLUE, BLACK, 0.0, 0.4, 0.0)).unwrap();
        list.draw(&equal, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5, RIGHT)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: Equal shaded the matching pixels only");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 0, 0], "{backend:?}: Equal against the cleared depth");
        // write: false leaves depth untouched.
        let no_write = make(ds(CompareOp::Less, false)).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&no_write, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.3, 0.0)).unwrap();
        list.draw(&less, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5, 0.0)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: write: false");
        // Depth bias moves a coplanar triangle in front; without it, Less rejects the coplanar draw.
        let biased = make(DepthState { compare: CompareOp::Less, write: true, bias: DepthBias { constant: -1000, slope: 0.0, clamp: 0.0 } }).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&less, 3, 2, 0, 0, &push(RED, BLACK, RIGHT, 0.5, 0.0)).unwrap();
        list.draw(&biased, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5, 0.0)).unwrap();
        list.draw(&less, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5, RIGHT)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: depth bias");
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: no bias, coplanar, Less rejects");
        // A clamp without a bias is accepted (even without Vulkan's depthBiasClamp) and does nothing.
        let clamp_only = make(DepthState { compare: CompareOp::Less, write: true, bias: DepthBias { constant: 0, slope: 0.0, clamp: 0.5 } }).unwrap();
        let (t, d) = (target(&device), depth(&device));
        let mut list = device.create_command_list().unwrap();
        begin_depth(&mut list, &t, &d, Load::Clear(1.0));
        list.draw(&less, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.5, 0.0)).unwrap();
        list.draw(&clamp_only, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.5, 0.0)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: a clamp alone adds no bias");
    }
}

#[test]
fn cull() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let (cw, ccw) = (verts(&device, &L), verts(&device, &L_CCW));
        for (mode, cw_drawn, ccw_drawn) in [(CullMode::None, true, true), (CullMode::Back, true, false), (CullMode::Front, false, true)] {
            let Some(a) = raster(&device, &cw, St { cull: Some(mode), ..Default::default() }) else { break };
            let b = raster(&device, &ccw, St { cull: Some(mode), ..Default::default() }).unwrap();
            let t = target(&device);
            let mut list = device.create_command_list().unwrap();
            begin(&mut list, &t, Load::Clear(BLACK));
            list.draw(&a, 3, 1, 0, 0, &solid(RED)).unwrap();
            list.draw(&b, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.0, RIGHT)).unwrap();
            list.end_render().unwrap();
            submit(&device, list);
            let on = |drawn| if drawn { [255, 0, 0, 255] } else { [0, 0, 0, 0] };
            assert_eq!(pixel(&device, &t, 2, 8), on(cw_drawn), "{backend:?}: {mode:?} clockwise");
            assert_eq!(pixel(&device, &t, 13, 8), on(ccw_drawn), "{backend:?}: {mode:?} counter-clockwise");
        }
    }
}

#[test]
fn topology() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let row = 1.0 - 8.5 / 8.0;
        let line = verts(&device, &[[-1.0, row, 0.0, 1.0], [1.0, row, 0.0, 1.0]]);
        let Some(lines) = raster(&device, &line, St { topology: Some(Topology::LineList), cull: Some(CullMode::None), ..Default::default() }) else { continue };
        let quad = verts(&device, &[[0.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]]);
        let strip = raster(&device, &quad, St { topology: Some(Topology::TriangleStrip), cull: Some(CullMode::None), ..Default::default() }).unwrap();
        let px = |x: f32, y: f32| [(x + 0.5) / 8.0 - 1.0, 1.0 - (y + 0.5) / 8.0, 0.0, 1.0];
        let pts = verts(&device, &[px(3.0, 3.0), px(12.0, 12.0)]);
        let point = |vs| raster(&device, &pts, St { vs: Some(vs), topology: Some(Topology::PointList), ..Default::default() });
        let points = if backend == BackendKind::Wgpu {
            // wgpu over D3D12 refuses PointSize at pipeline creation (naga's HLSL output has no
            // such builtin): an error then, and plain `vs` (WebGPU points are always one pixel).
            let vs = shaders::hlsl(SHADER, "vs_point", "vs_6_0");
            let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
            let desc = RasterizerDesc { rtv_formats: &[RGBA], topology: Topology::PointList, srv: &[&pts], push_size: 48, ..Default::default() };
            match device.create_rasterizer(&vs, &ps, desc) {
                Ok(r) => r,
                Err(e) => {
                    println!("{backend:?}: PointSize refused ({e:?}), points drawn with vs");
                    point("vs").unwrap()
                }
            }
        } else {
            point("vs_point").unwrap()
        };
        let (a, b, c) = (target(&device), target(&device), target(&device));
        // Indexed strips, with both index formats (wgpu bakes the format into the pipeline).
        let ib16 = gpu_bytes(&device, &[0u16, 1, 2, 3].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(), 2);
        let ib32 = u32s(&device, &[0, 1, 2, 3]);
        let indexed: Vec<(Texture, &Buffer, IndexFormat)> = vec![(target(&device), &ib16, IndexFormat::U16), (target(&device), &ib32, IndexFormat::U32)];
        let mut list = device.create_command_list().unwrap();
        for (t, r, n) in [(&a, &lines, 2), (&b, &strip, 4), (&c, &points, 2)] {
            begin(&mut list, t, Load::Clear(BLACK));
            list.draw(r, n, 1, 0, 0, &solid(RED)).unwrap();
            list.end_render().unwrap();
        }
        for (t, ib, format) in &indexed {
            begin(&mut list, t, Load::Clear(BLACK));
            list.set_index_buffer(*ib, 0, *format).unwrap();
            list.draw_indexed(&strip, 4, 1, 0, 0, 0, &solid(RED)).unwrap();
            list.end_render().unwrap();
        }
        submit(&device, list);
        for (t, _, format) in &indexed {
            assert_eq!(pixel(&device, t, 12, 2), [255, 0, 0, 255], "{backend:?}: indexed strip ({format:?}), first triangle");
            assert_eq!(pixel(&device, t, 12, 14), [255, 0, 0, 255], "{backend:?}: indexed strip ({format:?}), second triangle");
            assert_eq!(pixel(&device, t, 3, 8), [0, 0, 0, 0], "{backend:?}: indexed strip ({format:?}), left half empty");
        }
        assert_eq!(pixel(&device, &a, 5, 8), [255, 0, 0, 255], "{backend:?}: line");
        assert_eq!(pixel(&device, &a, 5, 4), [0, 0, 0, 0], "{backend:?}: off the line");
        assert_eq!(pixel(&device, &b, 12, 2), [255, 0, 0, 255], "{backend:?}: strip, first triangle");
        assert_eq!(pixel(&device, &b, 12, 14), [255, 0, 0, 255], "{backend:?}: strip, second triangle");
        assert_eq!(pixel(&device, &b, 3, 8), [0, 0, 0, 0], "{backend:?}: strip, left half empty");
        assert_eq!(pixel(&device, &c, 3, 3), [255, 0, 0, 255], "{backend:?}: first point");
        assert_eq!(pixel(&device, &c, 12, 12), [255, 0, 0, 255], "{backend:?}: second point");
        assert_eq!(pixel(&device, &c, 4, 3), [0, 0, 0, 0], "{backend:?}: one pixel per point");
    }
}

#[test]
fn viewport_and_scissor() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &FULL);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let constant = BlendState { color: BlendComponent { src: BlendFactor::Constant, dst: BlendFactor::Zero, op: BlendOp::Add }, ..Default::default() };
        let blend = raster(&device, &v, St { blend: &[constant], ..Default::default() }).unwrap();
        let (a, b, c, e) = (target(&device), target(&device), target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &a, Load::Clear(BLACK));
        list.set_viewport(Viewport { x: 8.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Dynamic state resets at begin_render: this pass sets a scissor (and a blend constant) only...
        begin(&mut list, &b, Load::Clear(BLACK));
        list.set_scissor(Rect { x: 0, y: 8, width: 8, height: 8 }).unwrap();
        list.set_blend_constant([0.2, 0.4, 0.6, 1.0]).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        // ...and these two set nothing: the whole target again, and a zero blend constant.
        begin(&mut list, &c, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(BLUE)).unwrap();
        list.end_render().unwrap();
        begin(&mut list, &e, Load::Clear(RED));
        list.draw(&blend, 3, 1, 0, 0, &solid([1.0, 1.0, 1.0, 1.0])).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &a, 12, 4), [255, 0, 0, 255], "{backend:?}: inside the viewport (top right)");
        assert_eq!(pixel(&device, &a, 4, 4), [0, 0, 0, 0], "{backend:?}: left of the viewport");
        assert_eq!(pixel(&device, &a, 12, 12), [0, 0, 0, 0], "{backend:?}: below the viewport");
        assert_eq!(pixel(&device, &b, 4, 12), [0, 255, 0, 255], "{backend:?}: inside the scissor (bottom left)");
        assert_eq!(pixel(&device, &b, 12, 12), [0, 0, 0, 0], "{backend:?}: outside the scissor");
        assert_eq!(pixel(&device, &c, 12, 4), [0, 0, 255, 255], "{backend:?}: the scissor reset (outside the old one)");
        assert_eq!(pixel(&device, &c, 4, 12), [0, 0, 255, 255], "{backend:?}: the scissor reset (inside the old one)");
        assert_eq!(pixel(&device, &e, 8, 8), [0, 0, 0, 255], "{backend:?}: the blend constant reset to zero");
    }
}

#[test]
fn indexed_draws() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let ib32 = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        let ib16 = gpu_bytes(&device, &[3u16, 4, 5, 0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(), 2);
        let cs = shaders::hlsl(
            "RWStructuredBuffer<uint> a : register(u0); [numthreads(1,1,1)] void main() { a[0] = 3; a[1] = 1; a[2] = 3; a[3] = 0; a[4] = 0; }",
            "main",
            "cs_6_0",
        );
        let args = u32s(&device, &[0; 5]);
        let fill = device.create_compute(&cs, ComputeDesc { uav: &[&args], ..Default::default() }).unwrap();
        let targets: Vec<Texture> = (0..7).map(|_| target(&device)).collect();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&fill, 1, 1, 1, &[]).unwrap();
        // u32, first_index.
        begin(&mut list, &targets[0], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 3, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // u16.
        begin(&mut list, &targets[1], Load::Clear(BLACK));
        list.set_index_buffer(&ib16, 0, IndexFormat::U16).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // base_vertex.
        begin(&mut list, &targets[2], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 3, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Instancing.
        begin(&mut list, &targets[3], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 2, 0, 0, 0, &push(RED, BLACK, RIGHT, 0.0, 0.0)).unwrap();
        list.end_render().unwrap();
        // Indirect, with arguments written by the dispatch above (a barrier hoisted before the pass).
        begin(&mut list, &targets[4], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        list.draw_indexed_indirect(&r, DrawIndirect::multi(&args, 0, 1, DRAW_INDEXED_INDIRECT_ARGS_SIZE), &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Index offset (bytes) on set_index_buffer.
        begin(&mut list, &targets[5], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 12, IndexFormat::U32).unwrap();
        list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        // Indirect with a GPU draw count: 1 of at most 2 (the second record would draw the left).
        let two = u32s(&device, &[3, 1, 3, 0, 0, 3, 1, 0, 0, 0]);
        let count = u32s(&device, &[1]);
        begin(&mut list, &targets[6], Load::Clear(BLACK));
        list.set_index_buffer(&ib32, 0, IndexFormat::U32).unwrap();
        let counted = match list.draw_indexed_indirect(&r, DrawIndirect { count: Some((&count, 0)), ..DrawIndirect::multi(&two, 0, 2, DRAW_INDEXED_INDIRECT_ARGS_SIZE) }, &solid(RED)) {
            Ok(()) => true,
            Err(Error::Unsupported(e)) => {
                println!("{backend:?}: indexed draw count skipped ({e})");
                false
            }
            Err(e) => panic!("{backend:?}: {e:?}"),
        };
        list.end_render().unwrap();
        submit(&device, list);
        let red = [255, 0, 0, 255];
        let none = [0, 0, 0, 0];
        let lr = |t: &Texture| (pixel(&device, t, 2, 8), pixel(&device, t, 13, 8));
        assert_eq!(lr(&targets[0]), (none, red), "{backend:?}: u32 indices, first_index");
        assert_eq!(lr(&targets[1]), (none, red), "{backend:?}: u16 indices");
        // D3D12's SV_VertexID does not include the base vertex (see the module doc of rasterizer.rs).
        let base = if backend == BackendKind::D3D12 { (red, none) } else { (none, red) };
        assert_eq!(lr(&targets[2]), base, "{backend:?}: base_vertex");
        assert_eq!(lr(&targets[3]), (red, red), "{backend:?}: instancing");
        assert_eq!(lr(&targets[4]), (none, red), "{backend:?}: draw_indexed_indirect");
        assert_eq!(lr(&targets[5]), (none, red), "{backend:?}: index buffer offset");
        if counted {
            assert_eq!(lr(&targets[6]), (none, red), "{backend:?}: draw_indexed_indirect with a draw count");
        }
    }
}

/// A pixel shader reading its colour from a descriptor heap (`push.color` is the index), over
/// the right triangle.
const HEAP_SHADER: &str = r#"
struct Push { uint color; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(0.1, 0), float2(1, 1), float2(1, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target0
{
    StructuredBuffer<float4> c = ResourceDescriptorHeap[push.color];
    return c[0];
}
"#;

/// A heap draw between two slot draws of one pass, after a pass and before another in the same
/// list: the pass state survives it (D3D12 keeps an untracked pass in one segment).
#[test]
fn heap_draws_in_a_pass() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        if !device.capabilities().heaps {
            continue;
        }
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            Err(Error::Unsupported(e)) => {
                println!("{backend:?}: heap draws skipped ({e})");
                continue;
            }
            Err(e) => panic!("{backend:?}: {e:?}"),
        };
        let (vs, ps) = (shaders::hlsl(HEAP_SHADER, "vs", "vs_6_6"), shaders::hlsl(HEAP_SHADER, "ps", "ps_6_6"));
        if let Err(e) = ps.compile(device.shader_binary_type()) {
            println!("{backend:?}: heap draws skipped ({e})");
            continue;
        }
        let blue = gpu_bytes(&device, &BLUE.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(), 16);
        let index = heap.add_srv(&blue).unwrap();
        let h = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], heap: Some(&heap), push_size: 4, ..Default::default() }).unwrap();
        let (a, t) = (target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &a, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
        list.draw(&h, 3, 1, 0, 0, &index.to_le_bytes()).unwrap();
        list.draw(&r, 3, 1, 0, 0, &solid(GREEN)).unwrap();
        list.end_render().unwrap();
        begin(&mut list, &a, Load::Load);
        list.draw(&r, 3, 1, 0, 0, &push(RED, BLACK, 0.0, 0.0, RIGHT)).unwrap();
        list.end_render().unwrap();
        // DontCare and store: false in a pass with a heap draw (both discard the target).
        let (u, d) = (target(&device), depth(&device));
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &u, load: Load::DontCare, store: false, resolve: None }], depth: Some(DepthTarget { view: &d, load: Load::DontCare, store: false, stencil: Load::DontCare, resolve: None }) }).unwrap();
        let hd = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(D32), heap: Some(&heap), push_size: 4, depth: DepthState { compare: CompareOp::Always, ..Default::default() }, ..Default::default() }).unwrap();
        list.draw(&hd, 3, 1, 0, 0, &index.to_le_bytes()).unwrap();
        list.end_render().unwrap();
        // Load and store: false: only the end of a pass with a heap draw discards. What it
        // discards is undefined, so (2, 8), which only the discard decides, is not read and no
        // later draw covers it; the green draw over the heap draw's pixel checks ordering only:
        // the next pass runs after the discard, not before it.
        let w = target(&device);
        begin(&mut list, &w, Load::Clear(RED));
        list.end_render().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &w, load: Load::Load, store: false, resolve: None }], depth: None }).unwrap();
        list.draw(&h, 3, 1, 0, 0, &index.to_le_bytes()).unwrap();
        list.end_render().unwrap();
        begin(&mut list, &w, Load::Load);
        list.draw(&r, 3, 1, 0, 0, &push(GREEN, BLACK, 0.0, 0.0, RIGHT)).unwrap();
        list.end_render().unwrap();
        submit(&device, list);
        assert_eq!(pixel(&device, &w, 13, 8), [0, 255, 0, 255], "{backend:?}: a pass after the discarding one");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 255, 255], "{backend:?}: the heap draw");
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: the slot draw after the heap draw, same pass");
        assert_eq!(pixel(&device, &a, 2, 8), [0, 255, 0, 255], "{backend:?}: the pass before");
        assert_eq!(pixel(&device, &a, 13, 8), [255, 0, 0, 255], "{backend:?}: the pass after");
    }
}

/// Writes the left triangle `L` into u0 and its indices into u1, after spinning for `push.spin`
/// iterations (so that work which does not wait for it reads zeros).
const FILL_L: &str = r#"
struct Push { uint spin; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
RWStructuredBuffer<float4> v : register(u0);
RWStructuredBuffer<uint> i : register(u1);
[numthreads(1, 1, 1)]
void main()
{
    uint x = 1;
    for (uint k = 0; k < push.spin; k++) x = x * 1664525 + 1013904223;
    if (x == 7) return;
    v[0] = float4(-1, -1, 0, 1); v[1] = float4(-1, 1, 0, 1); v[2] = float4(-0.1, 0, 0, 1);
    i[0] = 0; i[1] = 1; i[2] = 2;
}
"#;

/// Resources placed in a heap (untracked on Metal) in a pass: vertices and indices written by a
/// dispatch of the same list, drawn into a placed target, which a later copy reads. On Metal the
/// pass waits for the fence the dispatch updated and updates it for the copy.
#[test]
fn placed_resources_in_a_pass() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        if !device.capabilities().heaps {
            continue;
        }
        const ALIGN: u64 = 1 << 16;
        let heap = device.create_heap(HeapType::Default, 8 * ALIGN).unwrap();
        let v = device.create_buffer_placed(BufferDesc { size: 48, stride: 16, ..Default::default() }, Some((&heap, 0))).unwrap();
        let ib = device.create_buffer_placed(BufferDesc { size: 12, stride: 4, ..Default::default() }, Some((&heap, ALIGN))).unwrap();
        let t = match device.create_texture_placed(TextureDesc::d2(16, 16, RGBA), Some((&heap, 4 * ALIGN))) {
            Ok(t) => t,
            Err(e) => {
                println!("{backend:?}: placed targets skipped ({e:?})");
                continue;
            }
        };
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let fill = device.create_compute(&shaders::hlsl(FILL_L, "main", "cs_6_0"), ComputeDesc { uav: &[&v, &ib], push_size: 4, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        // Long enough for the pass to have to wait for it; macOS kills what holds up its screen.
        let iterations: u32 = if cfg!(target_vendor = "apple") { 1 << 17 } else { 1 << 20 };
        list.dispatch(&fill, 1, 1, 1, &iterations.to_le_bytes()).unwrap();
        begin(&mut list, &t, Load::Clear(BLACK));
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        // Many instances of one triangle: a pass that takes a while, for the copy after it.
        list.draw_indexed(&r, 3, 1 << 14, 0, 0, 0, &solid(RED)).unwrap();
        list.end_render().unwrap();
        let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        list.copy(&t, &rb, &CopyRegion::default()).unwrap();
        submit(&device, list);
        let all = rb.readback2d(t.row_pitch(), 16, 16, 4).unwrap();
        let at = |x: usize, y: usize| -> [u8; 4] { all[(y * 16 + x) * 4..][..4].try_into().unwrap() };
        assert_eq!(at(2, 8), [255, 0, 0, 255], "{backend:?}: drawn from placed vertices and indices");
        assert_eq!(at(13, 8), [0, 0, 0, 0], "{backend:?}: placed target cleared");
    }
}

/// Backends refuse blending on colour formats that cannot blend (integer formats) when they
/// create the pipeline, before any list; blendable formats are accepted.
#[test]
fn blending_needs_a_blendable_format() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &FULL);
        if raster(&device, &v, St::default()).is_none() {
            continue;
        }
        let over = BlendState { color: BlendComponent { src: BlendFactor::SrcAlpha, dst: BlendFactor::OneMinusSrcAlpha, op: BlendOp::Add }, ..Default::default() };
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let (blend, srv): ([BlendState; 1], [&Resource; 1]) = ([over], [&v]);
        let desc = |format: &'static [Format]| RasterizerDesc { rtv_formats: format, blend: &blend, srv: &srv, push_size: 48, ..Default::default() };
        match device.create_rasterizer(&vs, &ps, desc(&[Format::R32_UINT])) {
            Err(Error::Value(e)) => assert!(e.contains("R32_UINT") && e.contains("cannot blend"), "{backend:?}: unexpected message: {e}"),
            Err(e) => panic!("{backend:?}: blending an R32_UINT target gave {e:?}"),
            Ok(_) => panic!("{backend:?}: blending an R32_UINT target was accepted"),
        }
        device.create_rasterizer(&vs, &ps, desc(&[RGBA])).unwrap_or_else(|e| panic!("{backend:?}: blending an RGBA target: {e:?}"));
    }
}

/// Spec §7.11: run the whole file again with COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1; this test
/// proves the variable took effect.
#[test]
fn vulkan_render_path_follows_the_environment() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan {
            continue;
        }
        let forced = std::env::var("COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING").as_deref() == Ok("1");
        if forced {
            assert_eq!(device.debug_render_path(), "render-pass");
        } else {
            assert!(["dynamic-rendering", "render-pass"].contains(&device.debug_render_path()));
        }
    }
}

#[test]
fn one_shot_draw_indexed() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let t = target(&device);
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&t], srv: &[&v], push_size: 48, ..Default::default() }) {
            Err(Error::Unsupported(_)) => continue,
            other => other.unwrap(),
        };
        let ib = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        r.clear(BLACK).unwrap();
        r.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 3, 0, 0, &solid(RED)).unwrap();
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: one-shot indexed draw");
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 0, 0], "{backend:?}: loaded, not cleared");
        r.draw_indexed_submit(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &solid(GREEN)).unwrap().wait().unwrap();
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: draw_indexed_submit");
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: earlier draw kept");
        // A formats-only pipeline has nothing to draw into outside a pass.
        let f = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], srv: &[&v], push_size: 48, ..Default::default() }).unwrap();
        assert!(matches!(f.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}");
    }
}

/// A validation message the tests fail on: the hazards of tests/command_list.rs::no_hazards,
/// plus Vulkan validation errors.
fn reported(m: &str) -> bool {
    let simultaneous_uav = m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = !simultaneous_uav && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Reports of older validation layers known to be false (debug_common::old_layer_false).
    let known_false = debug_common::old_layer_false(m);
    (hazard || m.contains("VUID-")) && !known_false
}

/// No reported validation message so far (on debug devices). Vulkan's are process-wide: a
/// report may come from an earlier test of the process.
fn assert_clean(device: &Device, what: &str) {
    let messages = device.debug_messages();
    let reports: Vec<&String> = messages.iter().filter(|m| reported(m)).collect();
    assert!(reports.is_empty(), "{:?}: {what} (or a test before it): validation reports:
{reports:#?}", device.backend());
}

/// One-shot draws on a pipeline baked on 2D array targets go to slice 0, indexed or not.
#[test]
fn one_shot_draws_on_array_targets() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let t = device.create_texture(TextureDesc::d2(16, 16, RGBA).with_slices(2)).unwrap();
        let d = device.create_texture(TextureDesc::d2(16, 16, D32).with_slices(2)).unwrap();
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&t], dsv: Some(&d), srv: &[&v], push_size: 48, ..Default::default() }) {
            Err(Error::Unsupported(_)) => continue,
            other => other.unwrap(),
        };
        let ib = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        r.clear(BLACK).unwrap();
        r.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 3, 0, 0, &solid(RED)).unwrap();
        r.draw(3, 1, 0, 0, &solid(GREEN)).unwrap();
        assert_eq!(pixel(&device, &t, 13, 8), [255, 0, 0, 255], "{backend:?}: one-shot indexed draw into slice 0");
        assert_eq!(pixel(&device, &t, 2, 8), [0, 255, 0, 255], "{backend:?}: one-shot draw into slice 0");
        // In a pass of the caller's the array is a multiview pass, which this pipeline (one
        // view) does not draw in.
        let mut list = device.create_command_list().unwrap();
        match list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None }) {
            Ok(()) => assert!(value(list.draw(&r, 3, 1, 0, 0, &solid(GREEN))), "{backend:?}: a one view pipeline in a multiview pass"),
            Err(Error::Unsupported(_)) => assert!(device.capabilities().max_views < 2, "{backend:?}"),
            Err(e) => panic!("{backend:?}: {e}"),
        }
        drop(list);
        assert_clean(&device, "array targets");
    }
}

/// Clears of integer targets store the clear value converted, on every backend: through a pass's
/// `Load::Clear` and through `Rasterizer::clear`.
#[test]
fn integer_clears() {
    const UINT_SHADER: &str = "float4 vs(uint id : SV_VertexID) : SV_Position { return float4(0, 0, 0, 1); } uint4 ps() : SV_Target0 { return 0; }";
    const SINT_SHADER: &str = "float4 vs(uint id : SV_VertexID) : SV_Position { return float4(0, 0, 0, 1); } int4 ps() : SV_Target0 { return 0; }";
    for device in devices() {
        let backend = device.backend();
        for (format, value_f, expected, shader) in [(Format::R32_UINT, 7.0, 7u32, UINT_SHADER), (Format::R32_SINT, -5.0, (-5i32) as u32, SINT_SHADER)] {
            let t = match device.create_texture(TextureDesc::d2(16, 16, format)) {
                Ok(t) => t,
                Err(e) => {
                    println!("{backend:?}: {format:?} skipped ({e:?})");
                    continue;
                }
            };
            let read = |t: &Texture| u32::from_le_bytes(pixel(&device, t, 5, 5));
            let mut list = device.create_command_list().unwrap();
            match list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear([value_f, 0.0, 0.0, 0.0]))], depth: None }) {
                Ok(()) => {}
                Err(Error::Value(e)) | Err(Error::Unsupported(e)) => {
                    println!("{backend:?}: {format:?} target skipped ({e})");
                    continue;
                }
                Err(e) => panic!("{backend:?}: {e:?}"),
            }
            list.end_render().unwrap();
            submit(&device, list);
            assert_eq!(read(&t), expected, "{backend:?}: {format:?} cleared in a pass");
            if shaders::dxc::available() {
                let t2 = device.create_texture(TextureDesc::d2(16, 16, format)).unwrap();
                let vs = shaders::hlsl(shader, "vs", "vs_6_0");
                let ps = shaders::hlsl(shader, "ps", "ps_6_0");
                match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&t2], ..Default::default() }) {
                    Err(Error::Unsupported(e)) => println!("{backend:?}: {format:?} Rasterizer::clear skipped ({e})"),
                    r => {
                        r.unwrap().clear([value_f, 0.0, 0.0, 0.0]).unwrap();
                        assert_eq!(read(&t2), expected, "{backend:?}: {format:?} cleared by Rasterizer::clear");
                    }
                }
            }
        }
        assert_clean(&device, "integer clears");
    }
}

/// A mesh shader drawing the right triangle `R` in `push.color`.
const MESH: &str = r#"
struct Push { float4 color; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
struct V { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void ms(uint gi : SV_GroupIndex, out vertices V v[3], out indices uint3 tri[1])
{
    SetMeshOutputCounts(3, 1);
    float2 p[3] = { float2(0.1, 0), float2(1, 1), float2(1, -1) };
    v[gi].pos = float4(p[gi], 0, 1);
    if (gi == 0) tri[0] = uint3(0, 1, 2);
}
float4 ps() : SV_Target0 { return push.color; }
"#;

/// `draw_indirect` and `dispatch_mesh` inside a pass (mesh where the device has mesh shaders).
#[test]
fn indirect_and_mesh_draws_in_a_pass() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let mesh = if device.capabilities().mesh_shader {
            let (ms, ps) = (shaders::hlsl(MESH, "ms", "ms_6_5"), shaders::hlsl(MESH, "ps", "ps_6_5"));
            Some(device.create_mesh_rasterizer(None, &ms, &ps, RasterizerDesc { rtv_formats: &[RGBA], push_size: 16, ..Default::default() }).unwrap_or_else(|e| panic!("{backend:?}: {e}")))
        } else {
            println!("{backend:?}: in-pass mesh dispatch skipped (no mesh shaders)");
            None
        };
        // 3 vertices, 2 instances: the second instance lands on the right.
        let args = u32s(&device, &[3, 2, 0, 0]);
        let (a, b) = (target(&device), target(&device));
        let mut list = device.create_command_list().unwrap();
        begin(&mut list, &a, Load::Clear(BLACK));
        list.draw_indirect(&r, DrawIndirect::new(&args, 0), &push(RED, BLACK, RIGHT, 0.0, 0.0)).unwrap();
        list.end_render().unwrap();
        if let Some(m) = &mesh {
            begin(&mut list, &b, Load::Clear(BLACK));
            list.draw(&r, 3, 1, 0, 0, &solid(RED)).unwrap();
            list.dispatch_mesh(m, 1, 1, 1, &GREEN.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            list.end_render().unwrap();
        }
        submit(&device, list);
        assert_eq!(pixel(&device, &a, 2, 8), [255, 0, 0, 255], "{backend:?}: draw_indirect, first instance");
        assert_eq!(pixel(&device, &a, 13, 8), [255, 0, 0, 255], "{backend:?}: draw_indirect, second instance");
        if mesh.is_some() {
            assert_eq!(pixel(&device, &b, 2, 8), [255, 0, 0, 255], "{backend:?}: the draw before the mesh dispatch");
            assert_eq!(pixel(&device, &b, 13, 8), [0, 255, 0, 255], "{backend:?}: the mesh dispatch");
        }
    }
}

/// A target dropped after its pass, then a new one of the same format and size. On the Vulkan
/// fallback (forced here, as `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1` would) the cached
/// framebuffer of the dropped target leaves the cache (`forget_view`): a new view may reuse the
/// old handle, and a stale framebuffer would then attach a destroyed view.
#[test]
fn new_target_after_a_dropped_one() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let device = match device.debug_render_pass_fallback() {
            Some(fallback) => {
                assert_eq!(fallback.debug_render_path(), "render-pass", "{backend:?}");
                fallback
            }
            None => device,
        };
        let cached = device.debug_render_path() == "render-pass";
        let v = verts(&device, &L);
        let Some(r) = raster(&device, &v, St::default()) else { continue };
        let draw = |t: &Texture, c: [f32; 4], expected: [u8; 4]| {
            let mut list = device.create_command_list().unwrap();
            begin(&mut list, t, Load::Clear(BLACK));
            list.draw(&r, 3, 1, 0, 0, &solid(c)).unwrap();
            list.end_render().unwrap();
            submit(&device, list);
            assert_eq!(pixel(&device, t, 2, 8), expected, "{backend:?}: drawn");
            assert_eq!(pixel(&device, t, 13, 8), [0, 0, 0, 0], "{backend:?}: cleared");
        };
        let t1 = target(&device);
        draw(&t1, RED, [255, 0, 0, 255]);
        if cached {
            // The first target this device drew into: the only framebuffer in the cache.
            assert_eq!(device.debug_framebuffer_count(), 1, "{backend:?}: the framebuffer of T1 is cached");
        }
        drop(t1);
        if cached {
            assert_eq!(device.debug_framebuffer_count(), 0, "{backend:?}: dropping T1 forgot its framebuffer");
        }
        let t2 = target(&device);
        draw(&t2, GREEN, [0, 255, 0, 255]);
    }
}

/// One-shot indexed draws into baked colour and depth targets: each one loads and stores the
/// depth target, and `draw_indexed_async` resolves when its draw is done.
#[test]
fn one_shot_draw_indexed_with_depth() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let (t, d) = (target(&device), depth(&device));
        let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&t], dsv: Some(&d), srv: &[&v], push_size: 48, ..Default::default() }) {
            Err(Error::Unsupported(_)) => continue,
            other => other.unwrap(),
        };
        let ib = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        r.clear(BLACK).unwrap();
        pollster::block_on(r.draw_indexed_async(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &push(RED, BLACK, 0.0, 0.5, 0.0))).unwrap();
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: draw_indexed_async");
        // Farther (Less): rejected by the depth the first draw stored.
        r.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &push(GREEN, BLACK, 0.0, 0.7, 0.0)).unwrap();
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: depth kept between one-shot draws");
        r.draw_indexed(&ib, 0, IndexFormat::U32, 3, 1, 0, 0, 0, &push(BLUE, BLACK, 0.0, 0.3, 0.0)).unwrap();
        assert_eq!(pixel(&device, &t, 2, 8), [0, 0, 255, 255], "{backend:?}: nearer draw");
        assert_eq!(pixel(&device, &t, 13, 8), [0, 0, 0, 0], "{backend:?}: right half untouched");
    }
}

/// WebGPU allows depth bias on triangles only: wgpu refuses it on lines and points (`Value`),
/// the other backends accept it. A clamp without a bias is accepted everywhere.
#[test]
fn depth_bias_on_lines_and_points() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &L);
        if raster(&device, &v, St::default()).is_none() {
            continue;
        }
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
        for topology in [Topology::LineList, Topology::LineStrip, Topology::PointList] {
            // Vulkan needs a point size for points; wgpu over D3D12 refuses one (see `topology`).
            let vs = shaders::hlsl(SHADER, if topology == Topology::PointList && backend != BackendKind::Wgpu { "vs_point" } else { "vs" }, "vs_6_0");
            let make = |bias| {
                let depth = DepthState { bias, ..Default::default() };
                device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[RGBA], dsv_format: Some(D32), depth, topology, srv: &[&v], push_size: 48, ..Default::default() })
            };
            let biased = make(DepthBias { constant: -1000, slope: 0.0, clamp: 0.0 });
            if backend == BackendKind::Wgpu {
                assert!(value(biased), "{backend:?}: depth bias on {topology:?}");
            } else {
                biased.unwrap_or_else(|e| panic!("{backend:?}: depth bias on {topology:?}: {e:?}"));
            }
            make(DepthBias { constant: 0, slope: 0.0, clamp: 0.5 }).unwrap_or_else(|e| panic!("{backend:?}: a clamp alone on {topology:?}: {e:?}"));
        }
    }
}

/// Spec §7.12: on debug devices (`COMPUSHADY_TEST_DEBUG=1`) a pass-heavy list leaves no
/// validation reports. D3D12 GPU-based validation runs with `COMPUSHADY_SYNC_VALIDATION=1`; Vulkan
/// synchronization validation is on with every debug device. Vulkan messages are
/// process-wide, so this also sees what the tests before it reported (all of them with
/// `--test-threads=1`; `assert_clean` checks and drains them earlier in some tests).
#[test]
fn validation_is_clean() {
    if !shaders::dxc::available() || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
        println!("validation_is_clean skipped (needs COMPUSHADY_TEST_DEBUG=1)");
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let v = verts(&device, &[L, R].concat());
        let Some(r) = raster(&device, &v, St { depth: Some(D32), ..Default::default() }) else { continue };
        let (t, d) = (target(&device), depth(&device));
        let ib = u32s(&device, &[0, 1, 2, 3, 4, 5]);
        let mut list = device.create_command_list().unwrap();
        for i in 0..3 {
            list.begin_render(&RenderPassDesc { color: &[color(&t, if i == 0 { Load::Clear(BLACK) } else { Load::Load })], depth: Some(DepthTarget { view: &d, load: Load::Clear(1.0), store: true, stencil: Load::DontCare, resolve: None }) }).unwrap();
            list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
            list.draw_indexed(&r, 6, 1, 0, 0, 0, &push(RED, BLACK, 0.0, 0.1 * i as f32, 0.0)).unwrap();
            list.end_render().unwrap();
        }
        submit(&device, list);
        assert_eq!(pixel(&device, &t, 2, 8), [255, 0, 0, 255], "{backend:?}: drawn");
        let messages = device.debug_messages();
        let reports: Vec<&String> = messages.iter().filter(|m| reported(m)).collect();
        println!("{backend:?}: {} validation messages, {} reported", messages.len(), reports.len());
        for m in messages.iter().filter(|m| !reported(m)) {
            println!("  not reported: {}", m.chars().take(160).collect::<String>());
        }
        assert!(reports.is_empty(), "{backend:?} validation reports:\n{reports:#?}");
    }
}
