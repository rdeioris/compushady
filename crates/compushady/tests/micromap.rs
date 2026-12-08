//! Opacity micromaps (VK_EXT_opacity_micromap) on non-opaque triangles, seen by ray queries.
mod accel_common;

use accel_common::*;
use compushady::*;

/// One ray per thread straight down from (x, 10, z) of `origins[i]`. Non-opaque candidates are
/// counted and never committed: what is committed was opaque (by the micromap). Writes
/// [t or -1, primitive or -1, non-opaque candidates, 0].
const QUERY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
StructuredBuffer<float2> origins : register(t1);
RWStructuredBuffer<float4> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(origins[id.x].x, 10, origins[id.x].y);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    uint candidates = 0;
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            candidates++;
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        result[id.x] = float4(q.CommittedRayT(), q.CommittedPrimitiveIndex(), candidates, 0);
    else
        result[id.x] = float4(-1, -1, candidates, 0);
}
"#;

fn trace(device: &Device, tlas: &Tlas, origins: &[[f32; 2]]) -> Vec<[f32; 3]> {
    let shader = shaders::hlsl(QUERY, "main", "cs_6_5");
    let o = gpu_buffer(device, &bytes(origins), 8);
    let out = device.create_buffer(BufferDesc { size: 16 * origins.len() as u64, stride: 16, ..Default::default() }).unwrap();
    let c = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource(), &o], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(origins.len() as u32, 1, 1, &[]).unwrap();
    floats_of(device, &out).chunks(4).map(|c| [c[0], c[1], c[2]]).collect()
}

/// A triangle record of a micromap build.
fn record(data_offset: u32, level: u16, format: MicromapFormat) -> [u8; 8] {
    let mut r = [0u8; 8];
    r[..4].copy_from_slice(&data_offset.to_le_bytes());
    r[4..6].copy_from_slice(&level.to_le_bytes());
    r[6..].copy_from_slice(&format.raw().to_le_bytes());
    r
}

const TRIANGLES: u32 = 6;

/// Triangle k: (2k, .5, 0) (2k + 1, .5, 0) (2k, .5, 1), not opaque.
fn triangles(device: &Device) -> Buffer {
    let v: Vec<f32> = (0..TRIANGLES).flat_map(|k| {
        let x = 2.0 * k as f32;
        [x, 0.5, 0.0, x + 1.0, 0.5, 0.0, x, 0.5, 1.0]
    }).collect();
    gpu_buffer(device, &bytes(&v), 0)
}

fn origins() -> Vec<[f32; 2]> {
    (0..TRIANGLES).map(|k| [2.0 * k as f32 + 0.25, 0.25]).collect()
}

fn build(device: &Device, micromap: Option<(&Micromap, &Buffer)>, vertices: &Buffer) -> (Blas, Tlas) {
    let desc = GeometryDesc::Triangles {
        vertex_format: VertexFormat::F32x3,
        max_vertices: 3 * TRIANGLES,
        index_format: None,
        max_indices: 0,
        flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false },
    };
    let blas_desc = BlasDesc { geometry: &[desc], flags: AccelFlags::default() };
    let blas = match micromap {
        Some((m, indices)) => device
            .create_blas_with_micromaps(&blas_desc, &[Some(BlasMicromap { micromap: m, indices, index_offset: 0, index_format: IndexFormat::U32, base_triangle: 0 })])
            .unwrap(),
        None => device.create_blas_with(&blas_desc).unwrap(),
    };
    let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    let geometry = BlasGeometry::Triangles { vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3 * TRIANGLES, indices: None, index_offset: 0, index_count: 0 };
    list.build_blas(&blas, &[geometry], BuildMode::Build).unwrap();
    list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
    device.submit(list).unwrap().wait().unwrap();
    (blas, tlas)
}

/// Triangles 0..6 use: micromap triangle 0 (two-state, level 0, opaque), micromap triangle 1
/// (two-state, level 0, transparent), fully opaque, fully transparent, fully unknown
/// (transparent), micromap triangle 2 (four-state, level 1, all four micro-triangles opaque).
#[test]
fn special_indices_and_states() {
    let mut tested = 0;
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            continue;
        }
        tested += 1;
        let vertices = triangles(&device);
        // Without a micromap every triangle is a non-opaque candidate the shader never commits.
        let (_b, tlas) = build(&device, None, &vertices);
        for (k, r) in trace(&device, &tlas, &origins()).iter().enumerate() {
            assert_eq!(*r, [-1.0, -1.0, 1.0], "triangle {k} without a micromap");
        }

        let usage = [
            MicromapUsage { count: 2, subdivision_level: 0, format: MicromapFormat::TwoState },
            MicromapUsage { count: 1, subdivision_level: 1, format: MicromapFormat::FourState },
        ];
        let micromap = device.create_micromap(&usage).unwrap();
        micromap.set_label("test micromap");
        assert_eq!(micromap.triangles(), 3);
        assert!(micromap.size() > 0);
        // Opaque bit, transparent bit, four micro-triangles of state 1 (opaque).
        let data = gpu_buffer(&device, &[0x01, 0x00, 0x55, 0x00], 0);
        let records = gpu_buffer(&device, &[record(0, 0, MicromapFormat::TwoState), record(1, 0, MicromapFormat::TwoState), record(2, 1, MicromapFormat::FourState)].concat(), 0);
        let mut list = device.create_command_list().unwrap();
        list.build_micromap(&micromap, &data, 0, &records, 0).unwrap();
        device.submit(list).unwrap().wait().unwrap();

        let indices = gpu_buffer(&device, &bytes(&[0u32, 1, MICROMAP_FULLY_OPAQUE, MICROMAP_FULLY_TRANSPARENT, MICROMAP_FULLY_UNKNOWN_TRANSPARENT, 2]), 0);
        let (_b, tlas) = build(&device, Some((&micromap, &indices)), &vertices);
        // The BLAS keeps the micromap alive.
        drop(micromap);
        let got = trace(&device, &tlas, &origins());
        let want = [[9.5, 0.0, 0.0], [-1.0, -1.0, 0.0], [9.5, 2.0, 0.0], [-1.0, -1.0, 0.0], [-1.0, -1.0, 1.0], [9.5, 5.0, 0.0]];
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g[1..], w[1..], "triangle {k}: {g:?}");
            assert!((g[0] - w[0]).abs() < 1e-5, "triangle {k}: {g:?}");
        }
        clean(&device);
    }
    eprintln!("micromap devices tested: {tested}");
}

/// Bad offsets and sizes are refused before the GPU sees them.
#[test]
fn checks() {
    for device in rt_devices() {
        if !device.capabilities().opacity_micromap {
            assert!(matches!(device.create_micromap(&[MicromapUsage { count: 1, subdivision_level: 0, format: MicromapFormat::TwoState }]), Err(Error::Unsupported(_))));
            continue;
        }
        assert!(device.create_micromap(&[]).is_err());
        assert!(device.create_micromap(&[MicromapUsage { count: 1, subdivision_level: 99, format: MicromapFormat::FourState }]).is_err());
        let micromap = device.create_micromap(&[MicromapUsage { count: 4, subdivision_level: 0, format: MicromapFormat::TwoState }]).unwrap();
        let small = gpu_buffer(&device, &[0u8; 16], 0);
        let big = gpu_buffer(&device, &[0u8; 1024], 0);
        let mut list = device.create_command_list().unwrap();
        // 4 records need 32 bytes.
        assert!(list.build_micromap(&micromap, &big, 0, &small, 0).is_err());
        assert!(list.build_micromap(&micromap, &big, 4, &big, 0).is_err());
        assert!(list.build_micromap(&micromap, &big, 0, &big, 8).is_err());
        list.build_micromap(&micromap, &big, 0, &big, 256).unwrap();
        clean(&device);
    }
}
