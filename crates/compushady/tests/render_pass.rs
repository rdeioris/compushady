//! Render passes, raster state and index buffers
//! (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §7).
#![allow(dead_code)] // the helpers serve tests that later tasks append
use compushady::*;

/// Every backend with command lists (debug devices with `COMPUSHADY_TEST_DEBUG=1`).
fn list_devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true }).ok()?).ok() } else { Device::best(b).ok() })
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
    ColorTarget { view, load, store: true }
}

/// Open a pass on one colour target.
fn begin(list: &mut CommandList, t: &Texture, load: Load<[f32; 4]>) {
    list.begin_render(&RenderPassDesc { color: &[color(t, load)], depth: None }).unwrap();
}

/// Open a pass on one colour target (cleared to black) and a depth target.
fn begin_depth(list: &mut CommandList, t: &Texture, d: &Texture, depth_load: Load<f32>) {
    list.begin_render(&RenderPassDesc { color: &[color(t, Load::Clear(BLACK))], depth: Some(DepthTarget { view: d, load: depth_load, store: true }) }).unwrap();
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
        assert!(value(list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: &t, load: Load::Load, store: true }) })), "{backend:?}: colour as depth");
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
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&array, Load::Load)], depth: None })), "{backend:?}: an array target");
        if device.capabilities().sparse {
            // Sparse textures are never attachments.
            let sparse = device.create_texture(TextureDesc { sparse: true, ..TextureDesc::d2(256, 256, RGBA) }).unwrap();
            assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&sparse, Load::Load)], depth: None })), "{backend:?}: a sparse target");
        } else {
            println!("{backend:?}: sparse targets skipped (no sparse resources)");
        }

        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: Some(DepthTarget { view: &d, load: Load::Clear(1.0), store: true }) }).unwrap();
        assert!(value(list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None })), "{backend:?}: nested pass");
        assert!(value(list.copy(&a, &b, &CopyRegion::default())), "{backend:?}: copy in a pass");
        assert!(value(list.barrier(&[&a])), "{backend:?}: barrier in a pass");
        assert!(value(list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.8, max_depth: 0.2 })), "{backend:?}: depth range");
        assert!(value(list.set_scissor(Rect { x: 8, y: 0, width: 9, height: 1 })), "{backend:?}: scissor too large");
        assert!(value(list.set_index_buffer(&a, 2, IndexFormat::U32)), "{backend:?}: unaligned index offset");
        assert!(value(list.set_index_buffer(&t, 0, IndexFormat::U32)), "{backend:?}: a texture as index buffer");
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

        // Rule 1: nothing but draws and dynamic state inside a pass.
        let mut list = device.create_command_list().unwrap();
        let cs = shaders::hlsl("RWStructuredBuffer<uint> b : register(u0); [numthreads(1,1,1)] void main() { b[0] = 1; }", "main", "cs_6_0");
        let scratch = u32s(&device, &[0]);
        let other = u32s(&device, &[0]);
        let compute = device.create_compute(&cs, ComputeDesc { uav: &[&scratch], ..Default::default() }).unwrap();
        list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Clear(BLACK))], depth: None }).unwrap();
        assert!(matches!(list.dispatch(&compute, 1, 1, 1, &[]), Err(Error::Value(_))), "{backend:?}: dispatch in a pass");
        assert!(matches!(list.begin_render(&RenderPassDesc { color: &[color(&t, Load::Load)], depth: None }), Err(Error::Value(_))), "{backend:?}: nested pass");
        assert!(matches!(list.copy(&scratch, &other, &CopyRegion::default()), Err(Error::Value(_))), "{backend:?}: copy in a pass");
        assert!(matches!(list.draw_indexed(&r, 3, 1, 0, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: draw_indexed without an index buffer");
        assert!(matches!(device.submit(list), Err(Error::Value(_))), "{backend:?}: submit with an open pass");

        // Dynamic state and indexed draws need a pass.
        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.set_scissor(Rect { x: 0, y: 0, width: 1, height: 1 }), Err(Error::Value(_))), "{backend:?}: scissor outside a pass");
        // Rule 4: a formats-only pipeline cannot draw outside a pass.
        assert!(matches!(list.draw(&r, 3, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: draw outside a pass, no baked targets");

        // Scissor outside the target.
        begin(&mut list, &t, Load::Clear(BLACK));
        assert!(matches!(list.set_scissor(Rect { x: 8, y: 0, width: 9, height: 1 }), Err(Error::Value(_))), "{backend:?}: scissor too large");
        // Index buffer bounds.
        let ib = u32s(&device, &[0, 1, 2]);
        list.set_index_buffer(&ib, 0, IndexFormat::U32).unwrap();
        assert!(matches!(list.draw_indexed(&r, 3, 1, 1, 0, 0, &solid(RED)), Err(Error::Value(_))), "{backend:?}: indices past the end");
        assert!(matches!(list.set_index_buffer(&ib, 2, IndexFormat::U32), Err(Error::Value(_))), "{backend:?}: unaligned index offset");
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
