//! Helpers of the acceleration structure tests.
#![allow(dead_code)]
use compushady::*;

pub fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

/// Fails on validation reports (debug devices only), as tests/raytracing.rs.
pub fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Devices with inline ray tracing, when DXC is there; says why others are skipped.
pub fn rt_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            let ok = d.capabilities().raytracing;
            if !ok {
                println!("skipped: {:?} has no ray tracing", d.backend());
            }
            ok
        })
        .collect()
}

pub fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let size = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size) }.to_vec()
}

/// A GPU buffer holding `data` (`stride` 0: a raw buffer).
pub fn gpu_buffer(device: &Device, data: &[u8], stride: u32) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, stride, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

pub fn words_of(device: &Device, out: &Buffer) -> Vec<[u8; 4]> {
    let rb = device.create_buffer(BufferDesc { size: out.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| c.try_into().unwrap()).collect()
}

pub fn floats_of(device: &Device, out: &Buffer) -> Vec<f32> {
    words_of(device, out).into_iter().map(f32::from_le_bytes).collect()
}

/// Intersection results (`t`, barycentrics) are not bit-exact across vendors and Metal's
/// emulation: compare them within 1e-5. Integer-valued fields (ids, kinds) stay exact.
pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5), "{what}: {got:?}, expected {want:?}");
}

/// Spec §7 test 1: ray `i` goes down onto block i at x = SPACING * i; writes t, the primitive
/// index, the instance id and the barycentrics.
pub const BATCH: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(SPACING * id.x + 0.25, 5, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    uint o = id.x * 5;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        float2 b = q.CommittedTriangleBarycentrics();
        result[o] = q.CommittedRayT();
        result[o + 1] = q.CommittedPrimitiveIndex();
        result[o + 2] = q.CommittedInstanceID();
        result[o + 3] = b.x;
        result[o + 4] = b.y;
    }
    else
    {
        result[o] = -1;
    }
}
"#;

/// Block k of the shared buffers: vertices (2k, 0, 0) (2k+1, 0, 0) (2k, 0, 1); indices a
/// degenerate triangle (primitive 0), then the block's triangle starting at vertex k % 3
/// (primitive 1), so each rotation gives other barycentrics.
pub fn batch_buffers(device: &Device, count: u32) -> (Buffer, Buffer) {
    let mut v = Vec::new();
    let mut i = Vec::new();
    for k in 0..count {
        let x = 2.0 * k as f32;
        v.extend_from_slice(&[x, 0.0, 0.0, x + 1.0, 0.0, 0.0, x, 0.0, 1.0]);
        let r = k % 3;
        i.extend_from_slice(&[0u32, 0, 0, r, (r + 1) % 3, (r + 2) % 3]);
    }
    (gpu_buffer(device, &bytes(&v), 0), gpu_buffer(device, &bytes(&i), 0))
}

pub const BATCH_DESC: GeometryDesc = GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: Some(IndexFormat::U32), max_indices: 6, flags: GeometryFlags { opaque: true, no_duplicate_any_hit: false } };

pub fn batch_geometry<'a>(vertices: &'a Buffer, indices: &'a Buffer, k: u32) -> BlasGeometry<'a> {
    BlasGeometry::Triangles { vertices, vertex_offset: 36 * k as u64, vertex_stride: 12, vertex_count: 3, indices: Some(indices), index_offset: 24 * k as u64, index_count: 6 }
}

/// Trace one ray per block and check every hit (t 5, primitive 1, id 1000 + k, barycentrics of
/// the rotation).
pub fn check_batch(device: &Device, tlas: &Tlas, count: u32) {
    let out = device.create_buffer(BufferDesc { size: 20 * count as u64, stride: 4, ..Default::default() }).unwrap();
    let shader = shaders::hlsl_with(BATCH, "main", "cs_6_5", shaders::CompileOptions { defines: vec![("SPACING".into(), "2".into())], ..Default::default() });
    let c = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
    c.dispatch(count, 1, 1, &[]).unwrap();
    let r = floats_of(device, &out);
    for k in 0..count as usize {
        let bary = [[0.25, 0.25], [0.25, 0.5], [0.5, 0.25]][k % 3];
        let got = &r[k * 5..k * 5 + 5];
        assert_close(got, &[5.0, 1.0, 1000.0 + k as f32, bary[0], bary[1]], &format!("{:?}: block {k}", device.backend()));
    }
}
