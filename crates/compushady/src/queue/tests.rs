//! Queues and cross-queue waits against the fake backend (spec 2026-12-02-async-queues §9):
//! fences stay pending until waited for, so every wait the core inserts is visible.

use std::sync::{Arc, Mutex};

use crate::backend::{CrossQueue, SignaledFence, SwapchainImpl, Wait};
use crate::fake::{Log, fake, fake_queues};
use crate::tracker::{Access, State, Sub};
use crate::{
    AccelFlags, BlasDesc, BlasGeometry, BufferDesc, BuildMode, CommandList, ComputeDesc, CopyRegion, Device, Error, Fence, Format, GeometryDesc, GeometryFlags, Load, QueueKind, RasterizerDesc, RenderPassDesc, Resource,
    ShaderBinaryType, ShaderBlob, TextureDesc, Tlas, TlasDesc, TlasInstance, VertexFormat,
};

fn buffer(device: &Device) -> Resource {
    device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap()
}

fn texture(device: &Device, format: Format) -> Resource {
    device.create_texture(TextureDesc::d2(16, 16, format)).unwrap()
}

fn blob() -> ShaderBlob {
    ShaderBlob { binary_type: ShaderBinaryType::Spirv, code: vec![0; 4], entry_point: None, workgroup_size: [1, 1, 1] }
}

/// A list of `kind` copying `src` into `dst`.
fn copy(device: &Device, kind: QueueKind, src: &Resource, dst: &Resource) -> CommandList {
    let mut list = device.create_command_list_for(kind).unwrap();
    list.copy(src, dst, &CopyRegion::default()).unwrap();
    list
}

/// Submit a list copying `src` into `dst` on `kind`.
fn submit_copy(device: &Device, kind: QueueKind, src: &Resource, dst: &Resource) -> Fence {
    device.submit(copy(device, kind, src, dst)).unwrap()
}

/// The waits of the last submission.
fn last_waits(log: &Arc<Mutex<Log>>) -> Vec<Wait> {
    let mut w = log.lock().unwrap().submitted.last().unwrap().waits.clone();
    w.sort();
    w
}

/// The value of the last submission.
fn last_value(log: &Arc<Mutex<Log>>) -> (usize, u64) {
    let l = log.lock().unwrap();
    let s = l.submitted.last().unwrap();
    (s.queue, s.value)
}

fn value_error(r: crate::Result<()>, needle: &str) -> bool {
    matches!(r, Err(Error::Value(m)) if m.contains(needle))
}

#[test]
fn kind_table() {
    let (device, log) = fake_queues(3);
    log.lock().unwrap().timestamps = true;
    let (a, b) = (buffer(&device), buffer(&device));
    let depth = texture(&device, Format::D32_FLOAT);
    let stencil = texture(&device, Format::D24_UNORM_S8_UINT);
    let small = texture(&device, Format::R8_UNORM);
    let readback = device.create_buffer(BufferDesc { size: 8192, ..Default::default() }).unwrap();
    let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
    let raster = device.create_rasterizer(&blob(), &blob(), RasterizerDesc { rtv: &[&target], ..Default::default() }).unwrap();
    let compute = device.create_compute(&blob(), ComputeDesc::default()).unwrap();
    let rt = device.create_raytracer(&blob(), crate::RayTracerDesc::default()).unwrap();
    let geometry = [GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() }];
    let blas = device.create_blas_with(&BlasDesc { geometry: &geometry, flags: AccelFlags::default() }).unwrap();
    let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
    let instances = device.create_tlas_instances(1).unwrap();
    let queries = device.create_timestamps(2).unwrap();
    let tri = || [BlasGeometry::Triangles { vertices: &a, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }];
    let region = |src_offset: u64| CopyRegion { src_offset, size: 1024, ..Default::default() };
    // Every refusal: an Error::Value naming the list's kind, recording nothing.
    for kind in [QueueKind::Compute, QueueKind::Copy] {
        let name = format!("{} command list", kind.name());
        let mut list = device.create_command_list_for(kind).unwrap();
        assert_eq!(list.kind(), kind);
        let pass = RenderPassDesc { color: &[crate::ColorTarget { view: &target, load: Load::Load, store: true, resolve: None }], depth: None };
        assert!(value_error(list.begin_render(&pass), &name), "{kind:?} begin_render");
        assert!(value_error(list.draw(&raster, 3, 1, 0, 0, &[]), &name), "{kind:?} draw");
        let indirect = crate::DrawIndirect::new(&a, 0);
        assert!(value_error(list.draw_indirect(&raster, indirect, &[]), &name), "{kind:?} draw_indirect");
        assert!(value_error(list.draw_indexed(&raster, 3, 1, 0, 0, 0, &[]), &name), "{kind:?} draw_indexed");
        assert!(value_error(list.draw_indexed_indirect(&raster, indirect, &[]), &name), "{kind:?} draw_indexed_indirect");
        assert!(value_error(list.dispatch_mesh(&raster, 1, 1, 1, &[]), &name), "{kind:?} dispatch_mesh");
        let mesh = crate::DispatchMeshIndirect::new(&a, 0);
        assert!(value_error(list.dispatch_mesh_indirect(&raster, mesh, &[]), &name), "{kind:?} dispatch_mesh_indirect");
        assert!(value_error(list.clear(&raster, [0.0; 4]), &name), "{kind:?} clear");
        // Depth and stencil copies are main only, both ways.
        for (t, plane) in [(&depth, crate::Plane::All), (&stencil, crate::Plane::Depth), (&stencil, crate::Plane::Stencil)] {
            let r = list.copy(t, &readback, &CopyRegion { src_plane: plane, ..Default::default() });
            assert!(value_error(r.clone(), "depth or stencil"), "{kind:?} {plane:?} to buffer: {r:?}");
            let r = list.copy(&readback, t, &CopyRegion { dst_plane: plane, ..Default::default() });
            assert!(value_error(r.clone(), "depth or stencil"), "{kind:?} buffer to {plane:?}: {r:?}");
        }
        if kind == QueueKind::Copy {
            for r in [
                list.dispatch(&compute, 1, 1, 1, &[]),
                list.dispatch_indirect(&compute, &a, 0, &[]),
                list.dispatch_rays(&rt, 1, 1, 1, &[]),
                list.dispatch_rays_indirect(&rt, &a, 0, &[]),
                list.build_blas(&blas, &tri(), BuildMode::Build),
                list.build_tlas(&tlas, &[TlasInstance::new(&blas, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], 0)], BuildMode::Build),
                list.build_tlas_from(&tlas, &instances, BuildMode::Build),
                list.write_tlas_transforms(&instances, &a, 0, 0, 1),
            ] {
                assert!(value_error(r.clone(), &name), "copy list: {r:?}");
            }
            // Buffer-texture copies at an offset that is not a multiple of 4.
            let r = list.copy(&readback, &small, &region(2));
            assert!(value_error(r.clone(), "multiple of 4"), "{r:?}");
            let back = CopyRegion { dst_offset: 2, ..Default::default() };
            assert!(value_error(list.copy(&small, &readback, &back), "multiple of 4"));
            list.copy(&readback, &small, &region(4)).unwrap();
        }
        // The list stays usable.
        list.copy(&a, &b, &CopyRegion::default()).unwrap();
        if kind == QueueKind::Compute {
            list.write_timestamp(&queries, 0).unwrap();
            list.write_tlas_transforms(&instances, &a, 0, 0, 1).unwrap();
        }
        device.submit(list).unwrap();
    }
    // The same operations are fine on a main list (the refusals come from the kind).
    let mut main = device.create_command_list().unwrap();
    main.copy(&depth, &readback, &CopyRegion::default()).unwrap();
    main.copy(&readback, &small, &region(2)).unwrap();
    main.dispatch(&compute, 1, 1, 1, &[]).unwrap();
    main.clear(&raster, [0.0; 4]).unwrap();
    device.submit(main).unwrap();
    // An extra copy queue of the fake has no copy_timestamps; an aliased one follows
    // `timestamps` (spec §3.3).
    assert!(!device.capabilities().copy_timestamps);
    let (aliased, alog) = fake_queues(1);
    alog.lock().unwrap().timestamps = true;
    assert!(aliased.capabilities().copy_timestamps);
}

#[test]
fn copy_lists_refuse_timestamps_without_copy_timestamps() {
    let (device, log) = fake_queues(3);
    log.lock().unwrap().timestamps = true;
    let queries = device.create_timestamps(2).unwrap();
    let readback = device.create_buffer(BufferDesc { size: 64, heap_type: crate::HeapType::Readback, ..Default::default() }).unwrap();
    let mut list = device.create_command_list_for(QueueKind::Copy).unwrap();
    assert!(value_error(list.write_timestamp(&queries, 0), "copy_timestamps"));
    assert!(value_error(list.resolve_timestamps(&queries, 0..2, &readback, 0), "copy_timestamps"));
    let mut compute = device.create_command_list_for(QueueKind::Compute).unwrap();
    compute.write_timestamp(&queries, 0).unwrap();
}

#[test]
fn wrong_queue() {
    let (device, _) = fake_queues(3);
    let (a, b) = (buffer(&device), buffer(&device));
    for other in [QueueKind::Copy, QueueKind::Main] {
        let r = device.queue(other).submit(copy(&device, QueueKind::Compute, &a, &b));
        assert!(matches!(r, Err(Error::Value(_))), "{other:?}");
    }
    device.queue(QueueKind::Compute).submit(copy(&device, QueueKind::Compute, &a, &b)).unwrap();
    // Aliased queues check the kind too.
    let (aliased, _) = fake_queues(1);
    let (a, b) = (buffer(&aliased), buffer(&aliased));
    assert!(matches!(aliased.queue(QueueKind::Main).submit(copy(&aliased, QueueKind::Compute, &a, &b)), Err(Error::Value(_))));
}

#[test]
fn device_submit_routes_by_kind() {
    let (device, log) = fake_queues(3);
    let (a, b) = (buffer(&device), buffer(&device));
    let f = submit_copy(&device, QueueKind::Compute, &a, &b);
    assert_eq!(last_value(&log), (1, 1));
    assert_eq!(f.point(), Some((1, 1)));
    submit_copy(&device, QueueKind::Copy, &a, &b);
    assert_eq!(last_value(&log).0, 2);
    submit_copy(&device, QueueKind::Main, &a, &b);
    assert_eq!(last_value(&log).0, 0);
}

#[test]
fn write_then_read_waits() {
    let (device, log) = fake_queues(2);
    let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &a, &b);
    submit_copy(&device, QueueKind::Main, &b, &c);
    assert_eq!(last_waits(&log), [(1, 1)]);
}

#[test]
fn read_then_write_in_one_list_waits_for_readers() {
    let (device, log) = fake_queues(3);
    let (b, x, y, z) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
    // Read on the copy queue, in flight.
    submit_copy(&device, QueueKind::Copy, &b, &x);
    // A compute list that first reads b, then writes it.
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    list.copy(&b, &y, &CopyRegion::default()).unwrap();
    list.copy(&z, &b, &CopyRegion::default()).unwrap();
    device.submit(list).unwrap();
    assert_eq!(last_waits(&log), [(2, 1)]);
}

#[test]
fn read_then_write_waits() {
    let (device, log) = fake_queues(2);
    let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &b, &c);
    submit_copy(&device, QueueKind::Main, &a, &b);
    assert_eq!(last_waits(&log), [(1, 1)]);
}

#[test]
fn read_then_read_does_not() {
    let (device, log) = fake_queues(2);
    let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &a, &b);
    // a read on compute (in flight), then read on main: no wait.
    submit_copy(&device, QueueKind::Main, &a, &c);
    assert_eq!(last_waits(&log), []);
}

#[test]
fn read_then_read_with_differing_states_waits() {
    let (device, log) = fake_queues(2);
    let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &a, &b);
    log.lock().unwrap().cross = Some(CrossQueue::Differs);
    submit_copy(&device, QueueKind::Main, &a, &c);
    assert_eq!(last_waits(&log), [(1, 1)]);
    let asked = log.lock().unwrap().asked.clone();
    assert!(asked.contains(&(Access::CopySrc, 1, Access::CopySrc, 0)), "{asked:?}");
}

#[test]
fn reader_in_flight_is_asked() {
    let (device, log) = fake_queues(2);
    let (a, x, y, z) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &a, &x);
    submit_copy(&device, QueueKind::Main, &a, &y);
    assert_eq!(last_waits(&log), []);
    // The holder is main now, but the compute read may still run: asked.
    let asked_before = log.lock().unwrap().asked.len();
    log.lock().unwrap().cross = Some(CrossQueue::Differs);
    submit_copy(&device, QueueKind::Main, &a, &z);
    let asked = log.lock().unwrap().asked[asked_before..].to_vec();
    assert!(asked.contains(&(Access::CopySrc, 0, Access::CopySrc, 0)), "{asked:?}");
    assert_eq!(last_waits(&log), [(1, 1)]);
    // Once the compute read is known done, nothing is asked.
    device.wait_idle().unwrap();
    let asked_before = log.lock().unwrap().asked.len();
    submit_copy(&device, QueueKind::Main, &a, &z);
    assert_eq!(log.lock().unwrap().asked.len(), asked_before);
}

#[test]
fn two_readers_then_writer_waits_for_both() {
    let (device, log) = fake_queues(3);
    let (a, b, c, d) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Main, &a, &b);
    submit_copy(&device, QueueKind::Copy, &a, &c);
    submit_copy(&device, QueueKind::Compute, &d, &a);
    assert_eq!(last_waits(&log), [(0, 1), (2, 1)]);
}

fn bindless_compute(device: &Device) -> crate::Compute {
    device.create_compute(&blob(), ComputeDesc { bindless: 4, ..Default::default() }).unwrap()
}

#[test]
fn heap_pipeline_on_compute_then_main_waits() {
    let (device, log) = fake_queues(2);
    let (known, other) = (buffer(&device), buffer(&device));
    // `known` is known to the device (a main list used it and completed).
    submit_copy(&device, QueueKind::Main, &known, &other).wait().unwrap();
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    list.dispatch(&bindless_compute(&device), 1, 1, 1, &[]).unwrap();
    device.submit(list).unwrap();
    let compute = last_value(&log);
    // Resources the device knows: their next use waits for the heap pipeline.
    submit_copy(&device, QueueKind::Main, &known, &other);
    assert_eq!(last_waits(&log), [compute]);
    // A resource never seen: it waits too (fresh-dirty).
    let (fresh, sink) = (buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Main, &fresh, &sink);
    assert_eq!(last_waits(&log), [compute]);
}

#[test]
fn full_on_compute_does_not_clean_main() {
    let (device, log) = fake_queues(2);
    let (r, s) = (buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Main, &r, &s);
    // A heap pipeline on main: r is dirty, on main.
    let mut list = device.create_command_list().unwrap();
    list.dispatch(&bindless_compute(&device), 1, 1, 1, &[]).unwrap();
    device.submit(list).unwrap();
    // A compute list starting with a full barrier (and nothing unknown after it).
    let (x, y) = (buffer(&device), buffer(&device));
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    list.full_barrier().unwrap();
    list.copy(&x, &y, &CopyRegion::default()).unwrap();
    device.submit(list).unwrap();
    assert!(log.lock().unwrap().submitted.last().unwrap().full);
    // Main's dirt stays: the next main use of r still gets its dirty fix-up, and a new resource
    // its full barrier.
    let t = buffer(&device);
    submit_copy(&device, QueueKind::Main, &r, &t);
    let l = log.lock().unwrap();
    let last = l.submitted.last().unwrap();
    assert!(last.full, "fresh-dirty on main is still set");
    assert!(last.fixups.iter().any(|f| f.3), "r is still dirty: {:?}", last.fixups);
}

#[test]
fn barrier_then_other_queue_waits() {
    let (device, log) = fake_queues(2);
    let (r, a, b) = (buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Main, &r, &a).wait().unwrap();
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    list.barrier(&[&r]).unwrap();
    list.copy(&a, &b, &CopyRegion::default()).unwrap();
    device.submit(list).unwrap();
    let compute = last_value(&log);
    submit_copy(&device, QueueKind::Main, &r, &a);
    assert!(last_waits(&log).contains(&compute), "{:?}", last_waits(&log));
}

struct FakeSwapchain;

impl SwapchainImpl for FakeSwapchain {
    fn format(&self) -> Format {
        Format::B8G8R8A8_UNORM
    }
    fn color_space(&self) -> crate::ColorSpace {
        crate::ColorSpace::Srgb
    }
    fn size(&self) -> (u32, u32) {
        (16, 16)
    }
    fn present(&self, _texture: &dyn crate::backend::ResourceImpl, _x: u32, _y: u32) -> crate::Result<()> {
        Ok(())
    }
}

#[test]
fn present_after_compute_write_waits() {
    let (device, log) = fake_queues(2);
    let t = texture(&device, Format::R8G8B8A8_UNORM);
    let upload = device.create_buffer(BufferDesc { size: 8192, ..Default::default() }).unwrap();
    submit_copy(&device, QueueKind::Compute, &upload, &t);
    let compute = last_value(&log);
    let swapchain = crate::Swapchain { inner: Arc::new(FakeSwapchain), device: device.clone(), images: Default::default() };
    swapchain.present(&t, 0, 0).unwrap();
    assert_eq!(last_waits(&log), [compute]);
    let present = last_value(&log);
    assert_eq!(present.0, 0);
    // The present read t on main: a compute write of t waits for it.
    submit_copy(&device, QueueKind::Compute, &upload, &t);
    assert_eq!(last_waits(&log), [present]);
}

#[test]
fn sparse_bind_then_compute_use_waits() {
    let (device, log) = fake_queues(2);
    let (r, s) = (buffer(&device), buffer(&device));
    r.bind_tiles_submit(&[]).unwrap();
    let bind = last_value(&log);
    assert_eq!(bind.0, 0);
    submit_copy(&device, QueueKind::Compute, &r, &s);
    assert_eq!(last_waits(&log), [bind]);
}

/// A BLAS of one triangle over `vertices`, built by a main list with a TLAS of it.
fn blas_and_tlas(device: &Device, vertices: &Resource) -> (crate::Blas, Tlas) {
    let geometry = [GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 3, index_format: None, max_indices: 0, flags: GeometryFlags::default() }];
    let blas = device.create_blas_with(&BlasDesc { geometry: &geometry, flags: AccelFlags { allow_update: true, ..Default::default() } }).unwrap();
    let tlas = device.create_tlas_with(&TlasDesc { max_instances: 1, flags: AccelFlags::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.build_blas(&blas, &tri(vertices), BuildMode::Build).unwrap();
    list.build_tlas(&tlas, &[instance(&blas)], BuildMode::Build).unwrap();
    device.submit(list).unwrap();
    (blas, tlas)
}

fn tri(vertices: &Resource) -> [BlasGeometry<'_>; 1] {
    [BlasGeometry::Triangles { vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }]
}

fn instance(blas: &crate::Blas) -> TlasInstance<'_> {
    TlasInstance::new(blas, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], 0)
}

/// A list that writes transforms into TLAS instances or builds from them waits for their last
/// user on another queue, and needs no wait once that user is done. Where the backend encodes
/// builds when recorded (Metal) the core waits for the instances' last user (spec §12, Task 11);
/// where builds read them at execution the instances' buffer is a tracked resource (spec
/// 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not fenced").
#[test]
fn tlas_instances_wait_for_their_last_user() {
    for at_record in [true, false] {
        let (device, log) = fake_queues(2);
        log.lock().unwrap().instances_at_record = at_record;
        let (vertices, src) = (buffer(&device), buffer(&device));
        let (blas, tlas) = blas_and_tlas(&device, &vertices);
        let instances = device.create_tlas_instances(1).unwrap();
        instances.write(&[instance(&blas)]).unwrap();
        let write = |kind| {
            let mut list = device.create_command_list_for(kind).unwrap();
            list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
            device.submit(list).unwrap()
        };
        write(QueueKind::Main);
        let written = last_value(&log);
        let mut build = device.create_command_list_for(QueueKind::Compute).unwrap();
        build.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
        let built_fence = device.submit(build).unwrap();
        assert!(last_waits(&log).contains(&written), "at record {at_record}: the build waits for the write: {:?}", last_waits(&log));
        let built = last_value(&log);
        write(QueueKind::Main);
        assert!(last_waits(&log).contains(&built), "at record {at_record}: the write waits for the build that read them: {:?}", last_waits(&log));
        // A write on the same queue needs no wait; neither does one after the user is done.
        write(QueueKind::Main);
        assert_eq!(last_waits(&log), [], "at record {at_record}");
        write(QueueKind::Main).wait().unwrap();
        built_fence.wait().unwrap();
        write(QueueKind::Compute);
        assert_eq!(last_waits(&log), [], "at record {at_record}");
    }
}

/// Spec 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not fenced": builds from instances read
/// at execution and transform writes are ordinary uses. Their lists wait for nothing on another
/// queue that they don't use, and do wait for a BLAS the build reads, or a transform source,
/// written there. The lists begin with no full barrier.
#[test]
fn builds_from_instances_wait_only_for_what_they_use() {
    let (device, log) = fake_queues(2);
    let (vertices, src, a, b) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
    let (blas, tlas) = blas_and_tlas(&device, &vertices);
    let instances = device.create_tlas_instances(1).unwrap();
    instances.write(&[instance(&blas)]).unwrap();
    let full = |log: &Arc<Mutex<Log>>| log.lock().unwrap().submitted.last().unwrap().full;
    // Unrelated work on the compute queue: not waited for.
    submit_copy(&device, QueueKind::Compute, &a, &b);
    let mut list = device.create_command_list().unwrap();
    list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
    list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
    device.submit(list).unwrap();
    assert_eq!(last_waits(&log), []);
    assert!(!full(&log));
    // A BLAS refit on the compute queue: the next build from instances referencing it waits.
    let mut refit = device.create_command_list_for(QueueKind::Compute).unwrap();
    refit.build_blas(&blas, &tri(&vertices), BuildMode::Update).unwrap();
    device.submit(refit).unwrap();
    let refitted = last_value(&log);
    let mut list = device.create_command_list().unwrap();
    list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
    device.submit(list).unwrap();
    assert_eq!(last_waits(&log), [refitted]);
    assert!(!full(&log));
    // A transform source written on the compute queue: waited for.
    submit_copy(&device, QueueKind::Compute, &a, &src);
    let copied = last_value(&log);
    let mut list = device.create_command_list().unwrap();
    list.write_tlas_transforms(&instances, &src, 0, 0, 1).unwrap();
    device.submit(list).unwrap();
    assert_eq!(last_waits(&log), [copied]);
    // The instances written on main, built from on the compute queue: the build waits.
    let written = last_value(&log);
    let mut build = device.create_command_list_for(QueueKind::Compute).unwrap();
    build.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
    device.submit(build).unwrap();
    assert_eq!(last_waits(&log), [written]);
}

/// Errata "Tracked, not fenced": a recorded build from instances reads the BLASes the instances
/// reference at each submit. One written into them since the recording, and refit on another
/// queue, is waited for.
#[test]
fn recorded_builds_from_instances_wait_for_blases_written_since() {
    let (device, log) = fake_queues(2);
    let vertices = buffer(&device);
    let (old, tlas) = blas_and_tlas(&device, &vertices);
    let (new, _) = blas_and_tlas(&device, &vertices);
    let instances = device.create_tlas_instances(1).unwrap();
    instances.write(&[instance(&old)]).unwrap();
    let mut list = device.create_reusable_command_list().unwrap();
    list.build_tlas_from(&tlas, &instances, BuildMode::Build).unwrap();
    let recorded = list.finish().unwrap();
    device.submit_recorded(&recorded).unwrap().wait().unwrap();
    assert_eq!(last_waits(&log), []);
    instances.write(&[instance(&new)]).unwrap();
    let mut refit = device.create_command_list_for(QueueKind::Compute).unwrap();
    refit.build_blas(&new, &tri(&vertices), BuildMode::Update).unwrap();
    device.submit(refit).unwrap();
    let refitted = last_value(&log);
    device.submit_recorded(&recorded).unwrap();
    assert_eq!(last_waits(&log), [refitted]);
}

/// A list tracing through `tlas` with a ray query dispatch (the TLAS bound as an SRV).
fn trace(device: &Device, kind: QueueKind, tlas: &Tlas, out: &Resource) -> CommandList {
    let c = device.create_compute(&blob(), ComputeDesc { srv: &[tlas.resource()], uav: &[out], ..Default::default() }).unwrap();
    let mut list = device.create_command_list_for(kind).unwrap();
    list.dispatch(&c, 1, 1, 1, &[]).unwrap();
    list
}

#[test]
fn refit_after_trace_through_tlas_waits() {
    let (device, log) = fake_queues(2);
    let (vertices, out) = (buffer(&device), buffer(&device));
    let (blas, tlas) = blas_and_tlas(&device, &vertices);
    device.submit(trace(&device, QueueKind::Main, &tlas, &out)).unwrap();
    let traced = last_value(&log);
    assert_eq!(traced, (0, 2), "the trace comes after the builds");
    let mut refit = device.create_command_list_for(QueueKind::Compute).unwrap();
    refit.build_blas(&blas, &tri(&vertices), BuildMode::Update).unwrap();
    device.submit(refit).unwrap();
    // The trace read the BLAS through the TLAS: the refit waits for it, not only for the build.
    assert_eq!(last_waits(&log), [traced]);
}

#[test]
fn trace_then_refit_in_one_list_gets_a_barrier() {
    let (device, log) = fake(None);
    let (vertices, out) = (buffer(&device), buffer(&device));
    let (blas, tlas) = blas_and_tlas(&device, &vertices);
    let mut list = trace(&device, QueueKind::Main, &tlas, &out);
    let before = log.lock().unwrap().barrier_after.len();
    list.build_blas(&blas, &tri(&vertices), BuildMode::Update).unwrap();
    // The refit waits for the trace's read of the BLAS through the TLAS.
    let after = log.lock().unwrap().barrier_after[before..].to_vec();
    assert!(after.contains(&Access::AccelWrite), "{after:?}");
    device.submit(list).unwrap();
}

#[test]
fn tlas_rebuilt_since_recording_is_refused() {
    let (device, log) = fake_queues(2);
    let (vertices, out) = (buffer(&device), buffer(&device));
    let (_a, tlas) = blas_and_tlas(&device, &vertices);
    let (b, _) = blas_and_tlas(&device, &vertices);
    // Recorded against the TLAS's build of `_a`: trace, then refit `b`.
    let mut list = trace(&device, QueueKind::Main, &tlas, &out);
    list.build_blas(&b, &tri(&vertices), BuildMode::Update).unwrap();
    // Another submission rebuilds the TLAS over `b`.
    let mut rebuild = device.create_command_list().unwrap();
    rebuild.build_tlas(&tlas, &[instance(&b)], BuildMode::Build).unwrap();
    device.submit(rebuild).unwrap();
    assert!(matches!(device.submit(list), Err(Error::Value(m)) if m.contains("rebuilt")));
    // Without the refit, the list is fine, and reads the new build's BLAS: a compute refit of
    // that BLAS waits for it.
    let (c, _) = blas_and_tlas(&device, &vertices);
    let list = trace(&device, QueueKind::Main, &tlas, &out);
    let mut rebuild = device.create_command_list().unwrap();
    rebuild.build_tlas(&tlas, &[instance(&c)], BuildMode::Build).unwrap();
    device.submit(rebuild).unwrap();
    device.submit(list).unwrap();
    let traced = last_value(&log);
    let mut refit = device.create_command_list_for(QueueKind::Compute).unwrap();
    refit.build_blas(&c, &tri(&vertices), BuildMode::Update).unwrap();
    device.submit(refit).unwrap();
    assert_eq!(last_waits(&log), [traced]);
}

#[test]
fn transition_list_runs_on_main() {
    let (device, log) = fake_queues(3);
    let t = texture(&device, Format::D32_FLOAT);
    let (upload, readback) = (device.create_buffer(BufferDesc { size: 8192, ..Default::default() }).unwrap(), buffer(&device));
    // A depth texture written on main, then sampled on the compute queue.
    submit_copy(&device, QueueKind::Main, &upload, &t);
    let written = last_value(&log);
    let c = device.create_compute(&blob(), ComputeDesc { srv: &[&t], uav: &[&readback], ..Default::default() }).unwrap();
    log.lock().unwrap().cross = Some(CrossQueue::Transition);
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    list.dispatch(&c, 1, 1, 1, &[]).unwrap();
    device.submit(list).unwrap();
    assert_eq!(device.transition_list_count(), 1);
    let l = log.lock().unwrap();
    let n = l.submitted.len();
    let (tl, target) = (&l.submitted[n - 2], &l.submitted[n - 1]);
    assert_eq!((tl.queue, tl.settles), (0, 1), "the transition list settles t on main");
    // Its last user was main: queue order covers it.
    assert!(tl.waits.is_empty(), "{:?}", tl.waits);
    assert!(tl.value > written.1);
    assert_eq!(target.queue, 1);
    assert_eq!(target.waits, [(0, tl.value)]);
    drop(l);
    // Last written on another queue: the transition list waits for it.
    let t2 = texture(&device, Format::R8G8B8A8_UNORM);
    log.lock().unwrap().cross = None;
    let c2 = device.create_compute(&blob(), ComputeDesc { uav: &[&t2], ..Default::default() }).unwrap();
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    list.dispatch(&c2, 1, 1, 1, &[]).unwrap();
    device.submit(list).unwrap();
    let wrote = last_value(&log);
    log.lock().unwrap().cross = Some(CrossQueue::Transition);
    let sink = buffer(&device);
    let c3 = device.create_compute(&blob(), ComputeDesc { srv: &[&t2], uav: &[&sink], ..Default::default() }).unwrap();
    let mut main = device.create_command_list().unwrap();
    main.dispatch(&c3, 1, 1, 1, &[]).unwrap();
    device.submit(main).unwrap();
    assert_eq!(device.transition_list_count(), 2);
    let l = log.lock().unwrap();
    let n = l.submitted.len();
    let (tl, target) = (&l.submitted[n - 2], &l.submitted[n - 1]);
    assert_eq!((tl.queue, tl.settles), (0, 1));
    assert_eq!(tl.waits, [wrote]);
    assert_eq!(target.queue, 0);
    assert!(target.waits.is_empty(), "the transition list on main orders the target: {:?}", target.waits);
}

#[test]
fn copy_decay_sets_common() {
    let log = Arc::new(Mutex::new(Log { queues: 3, pending: true, copy_decays: true, ..Default::default() }));
    let device = Device::wrap(Arc::new(crate::fake::FakeDevice::new(log)), false);
    let t = texture(&device, Format::R8G8B8A8_UNORM);
    let upload = device.create_buffer(BufferDesc { size: 8192, ..Default::default() }).unwrap();
    submit_copy(&device, QueueKind::Copy, &upload, &t);
    let key = crate::resource_key(&t.inner);
    assert_eq!(device.state.lock().unwrap().states_of(key), [(Sub::Whole, State::COMMON)]);
    // Without the decay, the copy destination state stays.
    let (plain, _) = fake_queues(3);
    let t = texture(&plain, Format::R8G8B8A8_UNORM);
    let upload = plain.create_buffer(BufferDesc { size: 8192, ..Default::default() }).unwrap();
    submit_copy(&plain, QueueKind::Copy, &upload, &t);
    let key = crate::resource_key(&t.inner);
    assert_eq!(plain.state.lock().unwrap().states_of(key)[0].1.access, Access::CopyDst);
}

#[test]
fn waits_collapse() {
    let (device, log) = fake_queues(2);
    let src = buffer(&device);
    let bufs: Vec<Resource> = (0..3).map(|_| buffer(&device)).collect();
    for b in &bufs {
        submit_copy(&device, QueueKind::Compute, &src, b);
    }
    let out = buffer(&device);
    let mut list = device.create_command_list().unwrap();
    for b in &bufs {
        list.copy(b, &out, &CopyRegion::default()).unwrap();
    }
    device.submit(list).unwrap();
    assert_eq!(last_waits(&log), [(1, 3)]);
}

#[test]
fn known_done_needs_no_wait() {
    let (device, log) = fake_queues(2);
    let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &a, &b).wait().unwrap();
    submit_copy(&device, QueueKind::Main, &b, &c);
    assert_eq!(last_waits(&log), []);
}

/// What a submission's fix-ups, full flag, waits and queue were.
type Seen = (Vec<(Access, Access, usize, bool)>, bool, Vec<Wait>, usize);

/// A sequence of lists on `kinds`, as the fake backend saw them.
fn sequence(device: &Device, log: &Arc<Mutex<Log>>, kinds: [QueueKind; 4]) -> Vec<Seen> {
    let (a, b, c) = (buffer(device), buffer(device), buffer(device));
    submit_copy(device, kinds[0], &a, &b);
    submit_copy(device, kinds[1], &b, &c);
    let mut list = device.create_command_list_for(kinds[2]).unwrap();
    list.dispatch(&bindless_compute(device), 1, 1, 1, &[]).unwrap();
    list.copy(&c, &a, &CopyRegion::default()).unwrap();
    device.submit(list).unwrap();
    submit_copy(device, kinds[3], &a, &c);
    log.lock().unwrap().submitted.iter().map(|s| (s.fixups.clone(), s.full, s.waits.clone(), s.queue)).collect()
}

#[test]
fn aliased_queue_needs_no_wait() {
    let (device, log) = fake_queues(1);
    let aliased = sequence(&device, &log, [QueueKind::Compute, QueueKind::Main, QueueKind::Compute, QueueKind::Copy]);
    let (device, log) = fake_queues(1);
    let main = sequence(&device, &log, [QueueKind::Main; 4]);
    assert_eq!(aliased, main, "an aliased queue is the main queue");
    assert!(aliased.iter().all(|s| s.2.is_empty() && s.3 == 0));
}

#[test]
fn queue_wait_is_stored() {
    let (device, log) = fake_queues(2);
    let (a, b, c, d) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
    let f = submit_copy(&device, QueueKind::Compute, &a, &b);
    device.queue(QueueKind::Main).wait(&f).unwrap();
    // Only the next main list submission waits; the compute queue's does not.
    submit_copy(&device, QueueKind::Compute, &c, &d);
    assert_eq!(last_waits(&log), []);
    let (e, g) = (buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Main, &e, &g);
    assert_eq!(last_waits(&log), [(1, 1)]);
    submit_copy(&device, QueueKind::Main, &e, &g);
    assert_eq!(last_waits(&log), []);
    // An aliased queue (copy is main here) waiting for main: nothing.
    let main = submit_copy(&device, QueueKind::Main, &c, &d);
    device.queue(QueueKind::Copy).wait(&main).unwrap();
    submit_copy(&device, QueueKind::Main, &c, &d);
    assert_eq!(last_waits(&log), []);
    // A fence of completed work: nothing.
    let signaled = Fence::new(Arc::new(SignaledFence), crate::stamps::MAIN, Vec::new(), &device.waits, &device.lost);
    device.queue(QueueKind::Compute).wait(&signaled).unwrap();
    let (h, k) = (buffer(&device), buffer(&device));
    submit_copy(&device, QueueKind::Compute, &h, &k);
    assert_eq!(last_waits(&log), []);
    // A fence of another device goes to the backend, which decides, also when it is done.
    let (other, _) = fake_queues(2);
    let (x, y) = (buffer(&other), buffer(&other));
    let foreign = submit_copy(&other, QueueKind::Main, &x, &y);
    device.queue(QueueKind::Compute).wait(&foreign).unwrap();
    assert_eq!(log.lock().unwrap().foreign_waits, [(1, 0, 1)]);
    submit_copy(&device, QueueKind::Compute, &h, &k);
    assert_eq!(last_waits(&log), [], "not a wait of this device's own queues");
    foreign.wait().unwrap();
    assert!(foreign.is_done());
    device.queue(QueueKind::Compute).wait(&foreign).unwrap();
    assert_eq!(log.lock().unwrap().foreign_waits, [(1, 0, 1); 2]);
    log.lock().unwrap().no_foreign = true;
    assert!(matches!(device.queue(QueueKind::Compute).wait(&foreign), Err(Error::Unsupported(_))));
}

#[test]
fn fence_covers_its_queue() {
    let (device, _) = fake_queues(2);
    let (a, b, c, d) = (buffer(&device), buffer(&device), buffer(&device), buffer(&device));
    let main = submit_copy(&device, QueueKind::Main, &a, &b);
    let compute = submit_copy(&device, QueueKind::Compute, &c, &d);
    main.wait().unwrap();
    assert!(main.is_done());
    assert!(!compute.is_done(), "a main fence says nothing of a later compute submission");
}

#[test]
fn wait_idle_waits_for_every_queue() {
    let (device, _) = fake_queues(3);
    let (a, b) = (buffer(&device), buffer(&device));
    let fences: Vec<Fence> = [QueueKind::Main, QueueKind::Compute, QueueKind::Copy].into_iter().map(|k| submit_copy(&device, k, &a, &b)).collect();
    assert!(fences.iter().all(|f| !f.is_done()));
    device.wait_idle().unwrap();
    assert!(fences.iter().all(|f| f.is_done()));
}

/// A fake device with `queues` physical queues and timestamps (copy lists too), its fences
/// pending until waited for.
fn timestamp_device(queues: usize) -> (Device, Arc<Mutex<Log>>, crate::TimestampQueries, Resource) {
    let (device, log) = fake_queues(queues);
    {
        let mut l = log.lock().unwrap();
        l.timestamps = true;
        l.copy_timestamps = true;
    }
    let queries = device.create_timestamps(4).unwrap();
    let readback = device.create_buffer(BufferDesc { size: 64, heap_type: crate::HeapType::Readback, ..Default::default() }).unwrap();
    (device, log, queries, readback)
}

/// Submit a list of `kind` writing `slot`.
fn submit_write(device: &Device, kind: QueueKind, queries: &crate::TimestampQueries, slot: u32) -> Fence {
    let mut list = device.create_command_list_for(kind).unwrap();
    list.write_timestamp(queries, slot).unwrap();
    device.submit(list).unwrap()
}

/// Submit a list of `kind` resolving `slots`.
fn submit_resolve(device: &Device, kind: QueueKind, queries: &crate::TimestampQueries, slots: std::ops::Range<u32>, dst: &Resource) -> Fence {
    let mut list = device.create_command_list_for(kind).unwrap();
    list.resolve_timestamps(queries, slots, dst, 0).unwrap();
    device.submit(list).unwrap()
}

#[test]
fn resolve_on_main_waits_for_compute_write() {
    let (device, log, queries, readback) = timestamp_device(3);
    submit_write(&device, QueueKind::Compute, &queries, 1);
    let compute = last_value(&log);
    assert_eq!(compute.0, 1);
    submit_resolve(&device, QueueKind::Main, &queries, 0..4, &readback);
    assert_eq!(last_waits(&log), [compute], "the resolve waits for the list that wrote slot 1");
    // Slots only: no barrier of the timestamps reaches the backend.
    assert!(log.lock().unwrap().submitted.last().unwrap().fixups.iter().all(|f| f.1 == Access::CopyDst));
    // Known complete: no wait.
    let (device, log, queries, readback) = timestamp_device(3);
    submit_write(&device, QueueKind::Compute, &queries, 1).wait().unwrap();
    submit_resolve(&device, QueueKind::Main, &queries, 0..4, &readback);
    assert_eq!(last_waits(&log), []);
}

#[test]
fn write_on_two_queues_is_ordered() {
    let (device, log, queries, readback) = timestamp_device(3);
    submit_write(&device, QueueKind::Compute, &queries, 0);
    let compute = last_value(&log);
    // Write after write: the copy list's write waits for the compute one.
    submit_write(&device, QueueKind::Copy, &queries, 0);
    let copy = last_value(&log);
    assert_eq!(last_waits(&log), [compute]);
    submit_resolve(&device, QueueKind::Copy, &queries, 0..1, &readback);
    let copy_read = last_value(&log);
    assert_eq!(last_waits(&log), [], "the copy queue's own write");
    // Write after read and write: the next compute write waits for the copy queue's resolve.
    submit_write(&device, QueueKind::Compute, &queries, 0);
    assert_eq!(last_waits(&log), [copy_read.max(copy)]);
    // A slot written on main, resolved on compute (waits for the write), then on main: two
    // reads on two queues do not wait for each other.
    submit_write(&device, QueueKind::Main, &queries, 2);
    let main = last_value(&log);
    let fresh = || device.create_buffer(BufferDesc { size: 64, heap_type: crate::HeapType::Readback, ..Default::default() }).unwrap();
    submit_resolve(&device, QueueKind::Compute, &queries, 2..3, &fresh());
    let compute_read = last_value(&log);
    assert_eq!(last_waits(&log), [main]);
    let other = fresh();
    submit_resolve(&device, QueueKind::Main, &queries, 2..3, &other);
    assert_eq!(last_waits(&log), [], "read after read");
    // Write after read: a main write waits for the compute reader.
    submit_write(&device, QueueKind::Main, &queries, 2);
    assert_eq!(last_waits(&log), [compute_read]);
    // Another slot is independent.
    submit_write(&device, QueueKind::Main, &queries, 3);
    assert_eq!(last_waits(&log), []);
}

#[test]
fn resolves_take_slots_of_their_own_kind() {
    let (device, _log, queries, readback) = timestamp_device(3);
    submit_write(&device, QueueKind::Copy, &queries, 0);
    submit_write(&device, QueueKind::Compute, &queries, 1);
    // Copy-written slots resolve on copy lists only, the others on main and compute lists only.
    for kind in [QueueKind::Main, QueueKind::Compute] {
        let mut list = device.create_command_list_for(kind).unwrap();
        assert!(value_error(list.resolve_timestamps(&queries, 0..2, &readback, 0), "last written by copy lists"), "{kind:?}");
        list.resolve_timestamps(&queries, 1..4, &readback, 0).unwrap();
        device.submit(list).unwrap();
    }
    let mut copy = device.create_command_list_for(QueueKind::Copy).unwrap();
    assert!(value_error(copy.resolve_timestamps(&queries, 0..2, &readback, 0), "last written by main or compute lists"));
    copy.resolve_timestamps(&queries, 0..1, &readback, 0).unwrap();
    copy.resolve_timestamps(&queries, 2..4, &readback, 8).unwrap();
    // A slot rewritten in the list by the list's own kind resolves there.
    copy.write_timestamp(&queries, 1).unwrap();
    copy.resolve_timestamps(&queries, 0..4, &readback, 0).unwrap();
    device.submit(copy).unwrap();
    // The same rule where the queues alias the main one.
    let (device, _log, queries, readback) = timestamp_device(1);
    submit_write(&device, QueueKind::Copy, &queries, 0);
    let mut main = device.create_command_list().unwrap();
    assert!(value_error(main.resolve_timestamps(&queries, 0..1, &readback, 0), "last written by copy lists"));
}

#[test]
fn unwritten_slots_need_no_wait() {
    // Written on compute after the resolve was recorded: it resolves to 0, so nothing waits.
    let (device, log, queries, readback) = timestamp_device(3);
    let mut resolve = device.create_command_list_for(QueueKind::Main).unwrap();
    resolve.resolve_timestamps(&queries, 0..4, &readback, 0).unwrap();
    submit_write(&device, QueueKind::Compute, &queries, 0);
    device.submit(resolve).unwrap();
    assert_eq!(last_waits(&log), []);
    // With one queue, timestamps never wait.
    let (device, log, queries, readback) = timestamp_device(1);
    submit_write(&device, QueueKind::Compute, &queries, 0);
    submit_resolve(&device, QueueKind::Main, &queries, 0..4, &readback);
    assert_eq!(last_waits(&log), []);
}

#[test]
fn a_dropped_set_is_forgotten() {
    let (device, log, queries, readback) = timestamp_device(3);
    submit_write(&device, QueueKind::Compute, &queries, 0);
    let key = queries.written.key();
    assert!(device.state.lock().unwrap().has_records(key));
    drop(queries);
    assert!(!device.state.lock().unwrap().has_records(key), "the set's records go with it");
    drop((log, readback));
}

#[test]
fn compute_lists_refuse_timestamps_where_the_queue_cannot_write_them() {
    let (device, log, queries, readback) = timestamp_device(3);
    log.lock().unwrap().no_compute_timestamps = true;
    assert_eq!(device.queue(QueueKind::Compute).timestamp_period_ns(), 0.0);
    assert_eq!(device.queue(QueueKind::Main).timestamp_period_ns(), 1.0);
    let mut list = device.create_command_list_for(QueueKind::Compute).unwrap();
    assert!(value_error(list.write_timestamp(&queries, 0), "compute queue cannot write timestamps"));
    assert!(value_error(list.resolve_timestamps(&queries, 0..1, &readback, 0), "compute queue cannot write timestamps"));
    // The list stays usable.
    let (a, b) = (buffer(&device), buffer(&device));
    list.copy(&a, &b, &crate::CopyRegion::default()).unwrap();
    device.submit(list).unwrap();
}

#[test]
fn timestamp_periods_per_queue() {
    // An extra copy queue without copy_timestamps: 0.0.
    let (device, log) = fake_queues(3);
    log.lock().unwrap().timestamps = true;
    assert_eq!(device.queue(QueueKind::Copy).timestamp_period_ns(), 0.0);
    assert_eq!(device.queue(QueueKind::Compute).timestamp_period_ns(), 1.0);
    // Without timestamps every queue is 0.0.
    let (device, _) = fake_queues(3);
    assert!(QueueKind::ALL.iter().all(|k| device.queue(*k).timestamp_period_ns() == 0.0));
}

/// A fake device with `queues` physical queues and breadcrumbs, fences pending until waited for.
fn breadcrumb_device(queues: usize) -> (Device, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log { queues, pending: true, ..Default::default() }));
    (Device::wrap(Arc::new(crate::fake::FakeDevice::new(log.clone())), true), log)
}

/// Submit an empty list of `kind` labelled `label`.
fn submit_labelled(device: &Device, kind: QueueKind, label: &str) -> Fence {
    let mut list = device.create_command_list_for(kind).unwrap();
    list.set_label(label);
    device.submit(list).unwrap()
}

/// The report of a loss at the next submit.
fn lose(device: &Device, log: &Arc<Mutex<Log>>) -> crate::DeviceLostReport {
    log.lock().unwrap().lose_on_submit = true;
    match device.submit(device.create_command_list().unwrap()) {
        Err(Error::DeviceLost { report: Some(report), .. }) => *report,
        other => panic!("expected a loss with a report: {other:?}"),
    }
}

#[test]
fn lost_report_names_the_queue() {
    let (device, log) = breadcrumb_device(3);
    submit_labelled(&device, QueueKind::Main, "frame").wait().unwrap();
    let _upload = submit_labelled(&device, QueueKind::Copy, "upload");
    let report = lose(&device, &log);
    // The earliest list whose fence is not done: the copy queue's.
    assert_eq!((report.list.as_str(), report.queue), ("upload", QueueKind::Copy));
    assert_eq!(report.submission, 2);
}

#[test]
fn lost_picks_one_candidate_per_queue() {
    let (device, log) = breadcrumb_device(3);
    let _m1 = submit_labelled(&device, QueueKind::Main, "m1");
    let _c1 = submit_labelled(&device, QueueKind::Compute, "c1");
    let _m2 = submit_labelled(&device, QueueKind::Main, "m2");
    let _c2 = submit_labelled(&device, QueueKind::Compute, "c2");
    let done = submit_labelled(&device, QueueKind::Copy, "x1");
    done.wait().unwrap();
    let _x2 = submit_labelled(&device, QueueKind::Copy, "x2");
    let report = lose(&device, &log);
    assert_eq!((report.list.as_str(), report.queue), ("m1", QueueKind::Main));
    let picked: Vec<(QueueKind, &str, u64)> = report.candidates.iter().map(|c| (c.queue, c.list.as_str(), c.submission)).collect();
    // Each queue's earliest unfinished list, in queue order.
    assert_eq!(picked, [(QueueKind::Main, "m1", 1), (QueueKind::Compute, "c1", 2), (QueueKind::Copy, "x2", 6)]);
}

// Reusable lists on queues (spec 2026-12-02-async-queues §4.6).

/// A recorded list of `kind` copying `src` into `dst`.
fn recorded(device: &Device, kind: QueueKind, src: &Resource, dst: &Resource) -> crate::RecordedList {
    let mut list = device.create_reusable_command_list_for(kind).unwrap();
    list.copy(src, dst, &CopyRegion::default()).unwrap();
    list.finish().unwrap()
}

#[test]
fn recorded_lists_keep_their_kind() {
    let (device, log) = fake_queues(3);
    let (a, b) = (buffer(&device), buffer(&device));
    for (kind, queue) in [(QueueKind::Main, 0), (QueueKind::Compute, 1), (QueueKind::Copy, 2)] {
        let list = recorded(&device, kind, &a, &b);
        assert_eq!(list.kind(), kind);
        // Device::submit_recorded routes by kind, Queue::submit_recorded checks it.
        device.submit_recorded(&list).unwrap();
        assert_eq!(last_value(&log).0, queue, "{kind:?}");
        device.queue(kind).submit_recorded(&list).unwrap();
        assert_eq!(last_value(&log).0, queue, "{kind:?}");
    }
    assert_eq!(log.lock().unwrap().recorded_submits.len(), 6);
}

#[test]
fn recorded_list_on_the_wrong_queue() {
    let (device, log) = fake_queues(3);
    let (a, b) = (buffer(&device), buffer(&device));
    let list = recorded(&device, QueueKind::Compute, &a, &b);
    for other in [QueueKind::Main, QueueKind::Copy] {
        let r = device.queue(other).submit_recorded(&list);
        assert!(matches!(r, Err(Error::Value(m)) if m.contains("compute recorded list")), "{other:?}");
    }
    assert!(log.lock().unwrap().recorded_submits.is_empty());
    // Still usable; aliased queues check the kind too.
    device.queue(QueueKind::Compute).submit_recorded(&list).unwrap();
    let (aliased, _) = fake_queues(1);
    let (a, b) = (buffer(&aliased), buffer(&aliased));
    let list = recorded(&aliased, QueueKind::Compute, &a, &b);
    assert!(matches!(aliased.queue(QueueKind::Main).submit_recorded(&list), Err(Error::Value(_))));
    aliased.queue(QueueKind::Compute).submit_recorded(&list).unwrap();
}

#[test]
fn recorded_write_then_main_read_waits() {
    let (device, log) = fake_queues(2);
    let (a, b, c) = (buffer(&device), buffer(&device), buffer(&device));
    let list = recorded(&device, QueueKind::Compute, &a, &b);
    let mut values = Vec::new();
    for _ in 0..3 {
        // The recorded write of b waits for main's read of it (read -> write), from the second on.
        device.submit_recorded(&list).unwrap();
        let (queue, value) = last_value(&log);
        assert_eq!(queue, 1);
        let reads: Vec<Wait> = last_waits(&log);
        assert_eq!(reads, values.last().map(|v| vec![(0, *v)]).unwrap_or_default());
        submit_copy(&device, QueueKind::Main, &b, &c);
        assert_eq!(last_waits(&log), [(1, value)]);
        values.push(last_value(&log).1);
    }
}

#[test]
fn a_replayed_recorded_list_keeps_its_kind() {
    let (device, log) = fake_queues(3);
    log.lock().unwrap().no_native = true;
    let (a, b) = (buffer(&device), buffer(&device));
    let list = recorded(&device, QueueKind::Copy, &a, &b);
    device.queue(QueueKind::Copy).submit_recorded(&list).unwrap();
    assert_eq!(list.debug_replays(), 1);
    assert_eq!(last_value(&log).0, 2);
}

#[test]
fn a_busy_copy_is_waited_for_then_taken() {
    let (device, log) = fake_queues(2);
    let (a, b) = (buffer(&device), buffer(&device));
    let list = recorded(&device, QueueKind::Compute, &a, &b);
    // Free before the lock, taken by another submission by the time the lock is held: the core
    // waits (without the lock) and tries again, natively.
    log.lock().unwrap().ready_answers.extend([true, false]);
    device.submit_recorded(&list).unwrap();
    let l = log.lock().unwrap();
    assert_eq!((l.wait_readies, l.recorded_submits.len()), (1, 1));
    drop(l);
    assert_eq!((list.debug_replays(), list.debug_submit_count()), (0, 1));
    // Busy before the lock: a replay, as before.
    log.lock().unwrap().ready_answers.extend([false]);
    device.submit_recorded(&list).unwrap();
    assert_eq!(list.debug_replays(), 1);
    assert_eq!(log.lock().unwrap().wait_readies, 1);
}

/// Fire and forget: what a list uses outlives a fence dropped while the work runs, and is freed
/// by a later submission once the work has completed (D3D12 reported the early release as
/// corruption, ERROR 921, and the process could abort).
#[test]
fn a_dropped_pending_fence_keeps_its_resources_until_the_work_completes() {
    let (device, log) = fake_queues(1);
    let (a, b) = (buffer(&device), buffer(&device));
    let used = Arc::downgrade(&a.inner);
    drop(submit_copy(&device, QueueKind::Main, &a, &b));
    drop((a, b));
    assert!(used.upgrade().is_some(), "freed while its work runs");
    assert_eq!(device.waits.parked.len(), 1);
    // A submission while the work still runs frees nothing.
    let (c, d) = (buffer(&device), buffer(&device));
    let later = submit_copy(&device, QueueKind::Main, &c, &d);
    assert!(used.upgrade().is_some());
    // The work completes: the next submission frees its objects.
    later.wait().unwrap();
    assert!(used.upgrade().is_some(), "only a submission sweeps");
    let last = submit_copy(&device, QueueKind::Main, &c, &d);
    assert!(used.upgrade().is_none());
    assert_eq!(device.waits.parked.len(), 0);
    // A fence dropped after its work completed parks nothing.
    last.wait().unwrap();
    drop(last);
    assert_eq!(device.waits.parked.len(), 0);
    // The device goes with work running: it is waited for before its objects go.
    let (e, f) = (buffer(&device), buffer(&device));
    let used = Arc::downgrade(&e.inner);
    drop(submit_copy(&device, QueueKind::Main, &e, &f));
    let value = log.lock().unwrap().values[crate::stamps::MAIN];
    drop((later, c, d, e, f, device));
    assert!(used.upgrade().is_none());
    assert!(log.lock().unwrap().completed[crate::stamps::MAIN] >= value, "freed without waiting for the work");
}
