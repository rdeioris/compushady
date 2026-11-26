//! Inline ray tracing (BLAS/TLAS + RayQuery) on every backend that supports it.
use compushady::*;

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn gpu_buffer(device: &Device, data: &[u8]) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

// A ray straight down onto a triangle at y = 0 (instance 7); a procedural box far away
// (instance 9) must not be hit; a second ray is aimed at the box and commits t = 2.
const SHADER: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

float2 trace(float3 origin)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
            q.CommitProceduralPrimitiveHit(2.0);
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) return float2(-1, -1);
    return float2(q.CommittedRayT(), (float)q.CommittedInstanceID());
}

[numthreads(1, 1, 1)]
void main()
{
    float2 a = trace(float3(0.25, 5, 0.25));
    float2 b = trace(float3(50, 5, 0));
    result[0] = a.x; result[1] = a.y; result[2] = b.x; result[3] = b.y;
}
"#;

#[test]
fn ray_query_hits() {
    if !shaders::dxc::available() {
        eprintln!("DXC not available, skipping");
        return;
    }
    for backend in BackendKind::available() {
        let Ok(device) = Device::best(backend) else { continue };
        if !device.capabilities().raytracing {
            eprintln!("{}: no ray tracing, skipping", backend.name());
            continue;
        }
        let tri = gpu_buffer(&device, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]));
        let boxes = gpu_buffer(&device, &floats(&[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]));
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &tri, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_count: 0 }])
            .unwrap();
        let box_blas = device.create_blas(&[BlasGeometry::Aabbs { aabbs: &boxes, offset: 0, stride: 24, count: 1 }]).unwrap();
        let tlas = device.create_tlas(4).unwrap();
        let far = [[1.0, 0.0, 0.0, 50.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 7), TlasInstance::new(&box_blas, far, 9)]).unwrap();
        let shader = shaders::hlsl(SHADER, "main", "cs_6_5");
        let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let compute = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let r: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(r, vec![5.0, 7.0, 2.0, 9.0], "{}", backend.name());
        // acceleration structures cannot be copied
        assert!(tlas.resource().copy_to(&out, &CopyRegion::default()).is_err());
    }
}
