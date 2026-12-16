//! Cluster acceleration structures (VK_NV_cluster_acceleration_structure), seen by ray queries
//! and by a ray tracing pipeline.
mod accel_common;

use accel_common::*;
use compushady::*;

/// Cluster `k` is a square of two triangles around (4k, height, 0): four vertices, indices that
/// count from its first one.
const CLUSTERS: u32 = 6;

fn height(k: u32) -> f32 {
    1.0 + k as f32
}

struct Geometry {
    vertices: Buffer,
    indices: Buffer,
    clusters: Vec<Cluster>,
}

/// `lift`: added to every height. Vertices and indices start past the beginning of their buffers.
fn geometry(device: &Device, lift: f32) -> Geometry {
    let mut v = vec![f32::NAN; 4];
    let mut i = vec![0xffu8; 4];
    let mut clusters = Vec::new();
    for k in 0..CLUSTERS {
        let (x, y) = (4.0 * k as f32, height(k) + lift);
        for (dx, dz) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            v.extend([x + dx, y, dz, 0.0]);
        }
        i.extend([0, 1, 2, 2, 1, 3]);
        clusters.push(Cluster { id: 1000 + k, first_vertex: 4 * k, vertex_count: 4, first_index: 6 * k, triangle_count: 2, geometry: k % 3, flags: GeometryFlags::default() });
    }
    i.resize(i.len().next_multiple_of(4), 0xff);
    Geometry { vertices: gpu_buffer(device, &bytes(&v), 0), indices: gpu_buffer(device, &i, 0), clusters }
}

impl Geometry {
    fn input(&self) -> ClusterInput<'_> {
        ClusterInput { vertices: &self.vertices, vertex_offset: 16, vertex_stride: 16, indices: &self.indices, index_offset: 4, index_format: ClusterIndexFormat::U8 }
    }
}

const DESC: ClustersDesc = ClustersDesc { count: CLUSTERS, max_vertices: 4, max_triangles: 2, max_geometry: 2, vertex_format: VertexFormat::F32x3, prefer: BuildPreference::FastTrace };

/// Two rays down on every cluster, one per triangle: (height, geometry, primitive, cluster ID).
const QUERY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);

[[vk::ext_capability(5437)]]
[[vk::ext_extension("SPV_NV_cluster_acceleration_structure")]]
[[vk::ext_instruction(5345)]]
int cluster_id([[vk::ext_reference]] RayQuery<RAY_FLAG_NONE> q, int committed);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float side = id.x % 2 ? 0.5 : -0.5;
    RayDesc ray;
    ray.Origin = float3(4.0 * (id.x / 2) + side, 100, side);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 1000;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    float4 r = float4(-1, -1, -1, -1);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        r = float4(100 - q.CommittedRayT(), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex(), CLUSTER_ID);
    result[id.x] = r;
}
"#;

/// What the rays must see of a BLAS of `slots`.
fn expected(slots: &[u32], lift: f32, ids: bool) -> Vec<[f32; 4]> {
    (0..CLUSTERS * 2)
        .map(|r| {
            let k = r / 2;
            if slots.contains(&k) { [height(k) + lift, (k % 3) as f32, (r % 2) as f32, if ids { 1000.0 + k as f32 } else { -5.0 }] } else { [-1.0; 4] }
        })
        .collect()
}

struct Tracer {
    compute: Compute,
    out: Buffer,
}

impl Tracer {
    fn new(device: &Device, tlas: &Tlas, ids: bool) -> Self {
        let out = device.create_buffer(BufferDesc { size: 16 * 2 * CLUSTERS as u64, stride: 16, ..Default::default() }).unwrap();
        // The instruction only where it is asked for: a module that declares it needs the capability.
        let source = QUERY.replace("CLUSTER_ID", if ids { "cluster_id(q, 1)" } else { "-5" });
        let shader = shaders::hlsl(&source, "main", "cs_6_5");
        let compute = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        Self { compute, out }
    }

    fn check(&self, device: &Device, want: &[[f32; 4]], what: &str) {
        let got = floats_of(device, &self.out);
        for (r, (g, w)) in got.chunks(4).zip(want).enumerate() {
            assert!(g.iter().zip(w).all(|(g, w)| (g - w).abs() < 1e-3), "{what}: ray {r} saw {g:?}, expected {w:?}");
        }
    }
}

/// The devices with clusters; the others must say so.
fn cluster_devices() -> Vec<Device> {
    let mut found = Vec::new();
    for device in rt_devices() {
        if let Some(limits) = device.cluster_limits() {
            assert!(device.capabilities().cluster_acceleration);
            assert!(limits.max_vertices >= 64 && limits.max_triangles >= 64, "{limits:?}");
            println!("{:?} {}: {limits:?}", device.backend(), device.info().name);
            found.push(device);
        } else {
            assert!(!device.capabilities().cluster_acceleration);
            assert!(matches!(device.create_clusters(&DESC), Err(Error::Unsupported(_))), "{:?}", device.backend());
            println!("skipped: {:?} {} has no clusters", device.backend(), device.info().name);
        }
    }
    found
}

#[test]
fn rays_see_the_selected_clusters() {
    for device in cluster_devices() {
        let g = geometry(&device, 0.0);
        let set = device.create_clusters(&DESC).unwrap();
        set.set_label("clusters");
        assert_eq!(set.address(3), set.address(0) + 3 * set.slot_size());
        let blas = device.create_cluster_blas(&set, CLUSTERS).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let tracer = Tracer::new(&device, &tlas, true);
        // Everything in one list the first time, then a BLAS of other slots alone.
        for (n, slots) in [vec![0u32, 1, 2, 3, 4, 5], vec![2], vec![5, 0, 3]].iter().enumerate() {
            let mut list = device.create_command_list().unwrap();
            if n == 0 {
                list.build_clusters(&set, 0, &g.input(), &g.clusters[..4]).unwrap();
                list.build_clusters(&set, 4, &g.input(), &g.clusters[4..]).unwrap();
            }
            list.build_cluster_blas(&blas, ClusterRefs::Slots(slots)).unwrap();
            list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
            list.dispatch(&tracer.compute, 2 * CLUSTERS, 1, 1, &[]).unwrap();
            device.submit(list).unwrap().wait().unwrap();
            tracer.check(&device, &expected(slots, 0.0, true), &format!("slots {slots:?}"));
        }

        // The slots built again, higher, and the BLAS after them.
        let higher = geometry(&device, 10.0);
        let mut list = device.create_command_list().unwrap();
        list.build_clusters(&set, 0, &higher.input(), &higher.clusters).unwrap();
        list.build_cluster_blas(&blas, ClusterRefs::Slots(&[1, 4])).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        list.dispatch(&tracer.compute, 2 * CLUSTERS, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        tracer.check(&device, &expected(&[1, 4], 10.0, true), "built again");

        // The TLAS keeps the BLAS and the set.
        drop(blas);
        drop(set);
        tracer.compute.dispatch(2 * CLUSTERS, 1, 1, &[]).unwrap();
        tracer.check(&device, &expected(&[1, 4], 10.0, true), "after the set was dropped");
        clean(&device);
    }
}

/// A shader picks the clusters: it writes their addresses, the BLAS is built from them.
const PICK: &str = r#"
struct Push { uint2 base; uint slot_size; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
RWStructuredBuffer<uint2> refs : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint offset = (2 * id.x + 1) * push.slot_size;
    uint low = push.base.x + offset;
    refs[id.x] = uint2(low, push.base.y + (low < offset ? 1 : 0));
}
"#;

#[test]
fn a_shader_selects_the_clusters() {
    for device in cluster_devices() {
        let g = geometry(&device, 0.0);
        let set = device.create_clusters(&DESC).unwrap();
        let blas = device.create_cluster_blas(&set, 3).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let tracer = Tracer::new(&device, &tlas, false);
        let refs = device.create_buffer(BufferDesc { size: 24, stride: 8, ..Default::default() }).unwrap();
        let pick = device.create_compute(&shaders::hlsl(PICK, "main", "cs_6_0"), ComputeDesc { uav: &[&refs], push_size: 12, ..Default::default() }).unwrap();
        let base = set.address(0);
        let push = bytes(&[base as u32, (base >> 32) as u32, set.slot_size() as u32]);
        let mut list = device.create_command_list().unwrap();
        list.build_clusters(&set, 0, &g.input(), &g.clusters).unwrap();
        list.dispatch(&pick, 3, 1, 1, &push).unwrap();
        list.build_cluster_blas(&blas, ClusterRefs::Addresses { buffer: &refs, offset: 0, count: 3 }).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        list.dispatch(&tracer.compute, 2 * CLUSTERS, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        tracer.check(&device, &expected(&[1, 3, 5], 0.0, false), "slots 1, 3 and 5 picked by a shader");
        clean(&device);
    }
}

const PIPELINE: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
struct Payload { float4 hit; };

[shader("raygeneration")]
void raygen()
{
    uint i = DispatchRaysIndex().x;
    float side = i % 2 ? 0.5 : -0.5;
    RayDesc ray;
    ray.Origin = float3(4.0 * (i / 2) + side, 100, side);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 1000;
    Payload p;
    p.hit = float4(-1, -1, -1, -1);
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 0, 0, ray, p);
    result[i] = p.hit;
}

[shader("miss")]
void miss(inout Payload p) {}

[shader("closesthit")]
void hit(inout Payload p, BuiltInTriangleIntersectionAttributes a) { p.hit = float4(100 - RayTCurrent(), GeometryIndex(), PrimitiveIndex(), -5); }
"#;

#[test]
fn a_ray_tracing_pipeline_sees_clusters_beside_triangles() {
    for device in cluster_devices() {
        if !device.capabilities().raytracing_pipeline {
            continue;
        }
        let g = geometry(&device, 0.0);
        let set = device.create_clusters(&DESC).unwrap();
        let blas = device.create_cluster_blas(&set, 2).unwrap();
        // Slot 5's place is taken by a BLAS of triangles, at the same height.
        let (x, y) = (20.0f32, height(5));
        let square = gpu_buffer(&device, &bytes(&[x - 1.0, y, -1.0, x + 1.0, y, -1.0, x - 1.0, y, 1.0, x - 1.0, y, 1.0, x + 1.0, y, -1.0, x + 1.0, y, 1.0]), 0);
        let triangles = device.create_blas(&[BlasGeometry::Triangles { vertices: &square, vertex_offset: 0, vertex_stride: 12, vertex_count: 6, indices: None, index_offset: 0, index_count: 0 }]).unwrap();
        let tlas = device.create_tlas(2).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16 * 2 * CLUSTERS as u64, stride: 16, ..Default::default() }).unwrap();
        let rt = device
            .create_raytracer(
                &shaders::hlsl(PIPELINE, "", "lib_6_5"),
                RayTracerDesc { raygen: "raygen", miss: &["miss"], hit_groups: &[HitGroup::closest_hit("hit")], max_payload_size: 16, srv: &[tlas.resource()], uav: &[&out], ..Default::default() },
            )
            .unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_clusters(&set, 0, &g.input(), &g.clusters).unwrap();
        list.build_cluster_blas(&blas, ClusterRefs::Slots(&[0, 3])).unwrap();
        let instances = [TlasInstance::new(&blas, TlasInstance::IDENTITY, 0), TlasInstance::new(&triangles, TlasInstance::IDENTITY, 1)];
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        rt.dispatch_rays(2 * CLUSTERS, 1, 1, &[]).unwrap();
        // Every cluster hit has geometry 0 here (0 and 3 are 0 modulo 3): one hit group is enough.
        let mut want = expected(&[0, 3], 0.0, false);
        (want[10], want[11]) = ([y, 0.0, 0.0, -5.0], [y, 0.0, 1.0, -5.0]);
        Tracer { compute: Tracer::new(&device, &tlas, false).compute, out }.check(&device, &want, "pipeline");
        clean(&device);
    }
}

/// The arguments of the builds live as long as the recorded list: it runs again from new
/// contents of the same vertex buffer.
#[test]
fn a_recorded_list_builds_clusters_again() {
    for device in cluster_devices() {
        let (low, high) = (geometry(&device, 0.0), geometry(&device, 10.0));
        let set = device.create_clusters(&DESC).unwrap();
        let blas = device.create_cluster_blas(&set, 2).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let tracer = Tracer::new(&device, &tlas, false);
        let mut list = device.create_reusable_command_list().unwrap();
        list.build_clusters(&set, 0, &low.input(), &low.clusters).unwrap();
        list.build_cluster_blas(&blas, ClusterRefs::Slots(&[0, 5])).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)], BuildMode::Build).unwrap();
        list.dispatch(&tracer.compute, 2 * CLUSTERS, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for lift in [0.0, 10.0] {
            if lift > 0.0 {
                high.vertices.copy_to(&low.vertices, &CopyRegion::default()).unwrap();
            }
            for _ in 0..3 {
                device.submit_recorded(&recorded).unwrap().wait().unwrap();
            }
            tracer.check(&device, &expected(&[0, 5], lift, false), &format!("recorded, lift {lift}"));
        }
        clean(&device);
    }
}

#[test]
fn what_cannot_be_built_is_refused() {
    for device in cluster_devices() {
        let g = geometry(&device, 0.0);
        let limits = device.cluster_limits().unwrap();
        assert!(matches!(device.create_clusters(&ClustersDesc { max_vertices: limits.max_vertices + 1, ..DESC }), Err(Error::Value(_))));
        let set = device.create_clusters(&DESC).unwrap();
        assert!(matches!(device.create_cluster_blas(&set, 0), Err(Error::Value(_))));
        let blas = device.create_cluster_blas(&set, 2).unwrap();
        let refs = device.create_buffer(BufferDesc { size: 16, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.build_clusters(&set, 0, &g.input(), &g.clusters[..3]).unwrap();
        let value = |r: Result<()>, part: &str| match r {
            Err(Error::Value(m)) => assert!(m.contains(part), "{m}"),
            r => panic!("{part}: {r:?}"),
        };
        value(list.build_clusters(&set, 4, &g.input(), &g.clusters[..3]), "the set has 6");
        value(list.build_cluster_blas(&blas, ClusterRefs::Slots(&[3])), "never built");
        value(list.build_cluster_blas(&blas, ClusterRefs::Slots(&[6])), "the set has 6");
        value(list.build_cluster_blas(&blas, ClusterRefs::Slots(&[])), "takes 1 to 2");
        value(list.build_cluster_blas(&blas, ClusterRefs::Slots(&[0, 1, 2])), "takes 1 to 2");
        value(list.build_cluster_blas(&blas, ClusterRefs::Addresses { buffer: &refs, offset: 8, count: 2 }), "inside the buffer");
        value(list.build_cluster_blas(&blas, ClusterRefs::Addresses { buffer: &refs, offset: 4, count: 1 }), "a multiple of 8");
        value(list.build_blas(&blas, &[], BuildMode::Build), "build_cluster_blas");
        let plain = device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap();
        value(list.build_cluster_blas(&plain, ClusterRefs::Slots(&[0])), "not a BLAS of clusters");
        list.build_cluster_blas(&blas, ClusterRefs::Slots(&[0, 2])).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        clean(&device);
    }
}
