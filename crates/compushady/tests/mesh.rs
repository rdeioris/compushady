//! Mesh pipelines: mesh shaders, amplification shaders, indirect mesh dispatches.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

/// Devices with mesh shaders (the others must refuse mesh pipelines as Unsupported).
fn mesh_devices() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            if d.capabilities().mesh_shader {
                assert!(d.mesh_shader_limits().is_some(), "{:?}: mesh_shader without limits", d.backend());
                true
            } else {
                eprintln!("{:?} ({}): no mesh shaders, skipped", d.backend(), d.info().name);
                assert!(d.mesh_shader_limits().is_none());
                false
            }
        })
        .collect()
}

fn gpu_bytes(device: &Device, bytes: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn gpu_u32(device: &Device, values: &[u32]) -> Buffer {
    gpu_bytes(device, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), 4)
}

fn pixels(device: &Device, target: &Texture) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(target.row_pitch(), target.info().width(), target.info().height(), 4).unwrap()
}

const TILES: u32 = 8;
const RED: [u8; 4] = [255, 0, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

/// Which of the TILES vertical tiles (4 pixels wide each, in a 32 x 8 target) are drawn.
fn drawn_tiles(device: &Device, target: &Texture) -> Vec<u32> {
    let all = pixels(device, target);
    (0..TILES)
        .filter(|t| {
            let p = &all[((4 * 32 + t * 4 + 2) * 4) as usize..][..4];
            assert!(p == RED || p == BLACK, "tile {t}: unexpected color {p:?}");
            p == RED
        })
        .collect()
}

/// Mesh groups draw vertical tiles: `ms_direct` tile = group ID, `ms_amp` tile = an ID the
/// amplification shader chose (the tiles whose bit is set in `push.mask`).
const SHADER: &str = r#"
struct Push { uint mask; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
StructuredBuffer<float4> colors : register(t0);

struct Payload { uint ids[8]; };
groupshared Payload payload;
groupshared uint visible;

[numthreads(8, 1, 1)]
void as_main(uint gi : SV_GroupIndex)
{
    if (gi == 0) visible = 0;
    GroupMemoryBarrierWithGroupSync();
    if ((push.mask >> gi) & 1)
    {
        uint slot;
        InterlockedAdd(visible, 1, slot);
        payload.ids[slot] = gi;
    }
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(visible, 1, 1, payload);
}

struct V { float4 pos : SV_Position; };

float4 corner(uint tile, uint i)
{
    float w = 2.0 / 8.0;
    float x = -1.0 + w * (tile + (i >= 2 ? 1 : 0));
    float y = (i == 1 || i == 2) ? 1.0 : -1.0;
    return float4(x, y, 0, 1);
}

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms_direct(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices V v[4], out indices uint3 tri[2])
{
    SetMeshOutputCounts(4, 2);
    v[gi].pos = corner(gid.x, gi);
    if (gi < 2) tri[gi] = gi == 0 ? uint3(0, 1, 2) : uint3(0, 2, 3);
}

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms_amp(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, in payload Payload p, out vertices V v[4], out indices uint3 tri[2])
{
    SetMeshOutputCounts(4, 2);
    v[gi].pos = corner(p.ids[gid.x], gi);
    if (gi < 2) tri[gi] = gi == 0 ? uint3(0, 1, 2) : uint3(0, 2, 3);
}

float4 ps() : SV_Target { return colors[0]; }
"#;

fn red(device: &Device) -> Buffer {
    gpu_bytes(device, &[1.0f32, 0.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(), 16)
}

#[test]
fn unsupported_without_mesh_shaders() {
    for device in devices().into_iter().filter(|d| !d.capabilities().mesh_shader) {
        let target = device.create_texture(TextureDesc::d2(32, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let blob = Shader::from(ShaderBlob { binary_type: device.shader_binary_type(), code: vec![0; 4], entry_point: None, workgroup_size: [1, 1, 1] });
        let r = device.create_mesh_rasterizer(None, &blob, &blob, RasterizerDesc { rtv: &[&target], ..Default::default() });
        assert!(matches!(r, Err(Error::Unsupported(_))), "{:?}: expected Unsupported", device.backend());
    }
}

#[test]
fn mesh_shader_tiles() {
    if !shaders::dxc::available() {
        return;
    }
    for device in mesh_devices() {
        let backend = device.backend();
        let target = device.create_texture(TextureDesc::d2(32, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let colors = red(&device);
        let ms = shaders::hlsl(SHADER, "ms_direct", "ms_6_5");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_5");
        let r = device
            .create_mesh_rasterizer(None, &ms, &ps, RasterizerDesc { rtv: &[&target], named: &[("colors", &colors)], push_size: 4, ..Default::default() })
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert!(r.is_mesh());
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.dispatch_mesh(3, 1, 1, &[]).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(drawn_tiles(&device, &target), [0, 1, 2], "{backend:?}: dispatch_mesh(3)");

        // Wrong draw calls and limits.
        assert!(matches!(r.draw(3, 1, 0, 0, &[]), Err(Error::Value(_))), "{backend:?}: draw on a mesh pipeline");
        let limits = device.mesh_shader_limits().unwrap();
        assert!(matches!(r.dispatch_mesh(limits.max_groups_per_dimension[0] + 1, 1, 1, &[]), Err(Error::Value(_))));
        assert!(matches!(r.dispatch_mesh(65535, 65535, 1, &[]), Err(Error::Value(_))), "{backend:?}: total limit");
    }
}

#[test]
fn amplification_shader_culls() {
    if !shaders::dxc::available() {
        return;
    }
    for device in mesh_devices() {
        let backend = device.backend();
        let target = device.create_texture(TextureDesc::d2(32, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let colors = red(&device);
        let amp = shaders::hlsl(SHADER, "as_main", "as_6_5");
        let ms = shaders::hlsl(SHADER, "ms_amp", "ms_6_5");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_5");
        let r = device
            .create_mesh_rasterizer(Some(&amp), &ms, &ps, RasterizerDesc { rtv: &[&target], srv: &[&colors], push_size: 4, ..Default::default() })
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.dispatch_mesh(1, 1, 1, &0b1010_0101u32.to_le_bytes()).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(drawn_tiles(&device, &target), [0, 2, 5, 7], "{backend:?}: payload");
        // An amplification group that launches no mesh groups.
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.dispatch_mesh(1, 1, 1, &0u32.to_le_bytes()).unwrap();
        assert_eq!(drawn_tiles(&device, &target), [] as [u32; 0], "{backend:?}: empty DispatchMesh");
    }
}

#[test]
fn indirect_mesh_dispatches() {
    if !shaders::dxc::available() {
        return;
    }
    for device in mesh_devices() {
        let backend = device.backend();
        let limits = device.mesh_shader_limits().unwrap();
        let target = device.create_texture(TextureDesc::d2(32, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let colors = red(&device);
        let ms = shaders::hlsl(SHADER, "ms_direct", "ms_6_5");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_5");
        let r = device.create_mesh_rasterizer(None, &ms, &ps, RasterizerDesc { rtv: &[&target], srv: &[&colors], push_size: 4, ..Default::default() }).unwrap();
        // Two dispatches 16 bytes apart: 1 group, then 3 groups (tiles 0..3 in all).
        let args = gpu_u32(&device, &[1, 1, 1, 0, 3, 1, 1, 0]);
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.dispatch_mesh_indirect(DispatchMeshIndirect::multi(&args, 0, 2, 16), &[]).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(drawn_tiles(&device, &target), [0, 1, 2], "{backend:?}: two indirect dispatches");
        // Offset: the second dispatch alone.
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.dispatch_mesh_indirect(DispatchMeshIndirect::new(&args, 16), &[]).unwrap();
        assert_eq!(drawn_tiles(&device, &target), [0, 1, 2], "{backend:?}: offset");
        // Bad strides.
        assert!(matches!(r.dispatch_mesh_indirect(DispatchMeshIndirect::multi(&args, 0, 2, 8), &[]), Err(Error::Value(_))));
        assert!(matches!(r.dispatch_mesh_indirect(DispatchMeshIndirect::multi(&args, 0, 3, 16), &[]), Err(Error::Value(_))));

        let first_only = gpu_u32(&device, &[1]);
        let counted = DispatchMeshIndirect { count: Some((&first_only, 0)), ..DispatchMeshIndirect::multi(&args, 0, 2, 16) };
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        // The second dispatch would draw tiles 1 and 2 too: the count buffer stops it.
        let args2 = gpu_u32(&device, &[1, 1, 1, 0, 8, 1, 1, 0]);
        let counted2 = DispatchMeshIndirect { args: &args2, ..counted };
        match r.dispatch_mesh_indirect(counted2, &[]) {
            Ok(()) => {
                assert!(limits.indirect_count);
                assert_eq!(drawn_tiles(&device, &target), [0], "{backend:?}: count buffer");
            }
            Err(Error::Unsupported(_)) => assert!(!limits.indirect_count),
            Err(e) => panic!("{backend:?}: {e}"),
        }
    }
}

/// HLSL amplification and mesh shaders to MSL (DXC -> SPIR-V with SPV_EXT_mesh_shader ->
/// SPIRV-Cross): Metal 3 object/mesh functions with their threadgroup sizes. Runs without a Mac.
#[test]
fn msl_object_and_mesh_shaders() {
    if !shaders::dxc::available() || !cfg!(feature = "spirv-cross") {
        return;
    }
    let amp = shaders::hlsl(SHADER, "as_main", "as_6_5").compile(ShaderBinaryType::Msl).unwrap();
    let msl = std::str::from_utf8(&amp.code).unwrap();
    assert!(msl.contains("[[object]]"), "{msl}");
    assert!(msl.contains("set_threadgroups_per_grid"), "{msl}");
    assert_eq!(amp.workgroup_size, [8, 1, 1]);
    let ms = shaders::hlsl(SHADER, "ms_amp", "ms_6_5").compile(ShaderBinaryType::Msl).unwrap();
    let msl = std::str::from_utf8(&ms.code).unwrap();
    assert!(msl.contains("[[mesh]]"), "{msl}");
    assert!(msl.contains("[[payload]]"), "{msl}");
    assert_eq!(ms.workgroup_size, [4, 1, 1]);
    // The SPIR-V itself uses the EXT extension (what VK_EXT_mesh_shader drivers take).
    let spirv = shaders::hlsl(SHADER, "ms_direct", "ms_6_5").compile(ShaderBinaryType::Spirv).unwrap();
    let words: Vec<u32> = spirv.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert!(words.windows(2).any(|w| w[0] & 0xffff == 15 && w[1] == 5365), "no MeshEXT OpEntryPoint");
}

/// The same work on debug devices (D3D12 debug layer, Vulkan validation layers): no messages.
#[test]
fn no_validation_messages() {
    if !shaders::dxc::available() {
        return;
    }
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    for kind in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)) {
        let Ok(found) = Device::discover_with(kind, BackendOptions { debug: true, ..Default::default() }) else { continue };
        let Some(device) = found.into_iter().find(|d| d.capabilities().mesh_shader) else { continue };
        let target = device.create_texture(TextureDesc::d2(32, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let depth = device.create_texture(TextureDesc::d2(32, 8, Format::D32_FLOAT)).unwrap();
        let colors = red(&device);
        let amp = shaders::hlsl(SHADER, "as_main", "as_6_5");
        let ms = shaders::hlsl(SHADER, "ms_amp", "ms_6_5");
        let ps = shaders::hlsl(SHADER, "ps", "ps_6_5");
        let r = device
            .create_mesh_rasterizer(Some(&amp), &ms, &ps, RasterizerDesc { rtv: &[&target], dsv: Some(&depth), srv: &[&colors], push_size: 4, ..Default::default() })
            .unwrap();
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.dispatch_mesh(1, 1, 1, &0xffu32.to_le_bytes()).unwrap();
        let args = gpu_u32(&device, &[1, 1, 1, 0, 1, 1, 1, 0]);
        let count = gpu_u32(&device, &[2]);
        let counted = DispatchMeshIndirect { count: Some((&count, 0)), ..DispatchMeshIndirect::multi(&args, 0, 2, 16) };
        match r.dispatch_mesh_indirect(counted, &0x3u32.to_le_bytes()) {
            Ok(()) | Err(Error::Unsupported(_)) => {}
            Err(e) => panic!("{kind:?}: {e}"),
        }
        assert_eq!(drawn_tiles(&device, &target), [0, 1, 2, 3, 4, 5, 6, 7], "{kind:?}");
        let messages: Vec<String> = device.debug_messages().into_iter().filter(|m| !m.to_lowercase().contains("info"))
            // Performance hint of Rasterizer::clear on textures created without a clear value.
            .filter(|m| !m.contains("did not pass any clear value"))
            .collect();
        assert!(messages.is_empty(), "{kind:?} debug messages:\n{}", messages.join("\n"));
    }
}

#[test]
fn vertex_rasterizer_refuses_dispatch_mesh() {
    if !shaders::dxc::available() {
        return;
    }
    const VS: &str = "float4 vs(uint id : SV_VertexID) : SV_Position { return 0; } float4 ps() : SV_Target { return 1; }";
    for device in devices() {
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let vs = shaders::hlsl(VS, "vs", "vs_6_0");
        let ps = shaders::hlsl(VS, "ps", "ps_6_0");
        let Ok(r) = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() }) else { continue };
        assert!(!r.is_mesh());
        assert!(matches!(r.dispatch_mesh(1, 1, 1, &[]), Err(Error::Value(_))), "{:?}", device.backend());
    }
}

/// Metal has no acceleration structure bindings in mesh stages: a mesh pipeline with a TLAS is
/// refused as Unsupported (vertex and pixel pipelines get ray queries).
#[test]
fn metal_mesh_pipeline_refuses_a_tlas() {
    if !shaders::dxc::available() {
        return;
    }
    const RT: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
struct V { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms(uint gi : SV_GroupIndex, out vertices V v[4], out indices uint3 tri[2])
{
    SetMeshOutputCounts(4, 2);
    v[gi].pos = float4(0, 0, 0, 1);
    if (gi < 2) tri[gi] = uint3(0, 1, 2);
}
float4 ps() : SV_Target
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 1);
    ray.Direction = float3(0, 0, -1);
    ray.TMin = 0;
    ray.TMax = 10;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float4(1, 1, 1, 1) : float4(0, 0, 0, 1);
}
"#;
    for device in mesh_devices() {
        if device.backend() != BackendKind::Metal {
            println!("skipped: {:?} is not Metal", device.backend());
            continue;
        }
        if !device.capabilities().raytracing {
            println!("skipped: Metal device without ray tracing");
            continue;
        }
        let tri: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let v = gpu_bytes(&device, &tri, 0);
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &v, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let ms = shaders::hlsl(RT, "ms", "ms_6_5");
        let ps = shaders::hlsl(RT, "ps", "ps_6_5");
        let r = device.create_mesh_rasterizer(None, &ms, &ps, RasterizerDesc { rtv: &[&target], srv: &[tlas.resource()], ..Default::default() });
        assert!(matches!(r, Err(Error::Unsupported(_))), "Metal: a mesh pipeline with a TLAS must be Unsupported");
    }
}
