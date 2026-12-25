//! Native device and resource adoption (spec 2026-12-08-native-adopt): an exporter and an
//! adopter Device over one native device, in one process.

mod debug_common;
use compushady::*;
use debug_common::*;

const FILL: &str = "RWByteAddressBuffer b : register(u0); [numthreads(64, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { b.Store(t.x * 4, t.x * 3 + 1); }";
const DOUBLE: &str = "RWByteAddressBuffer b : register(u0); [numthreads(64, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { b.Store(t.x * 4, b.Load(t.x * 4) * 2); }";
const PAINT: &str = "RWTexture2D<float4> t : register(u0); [numthreads(8, 8, 1)] void main(uint3 i : SV_DispatchThreadID) { t[i.xy] = float4(i.x / 255.0, i.y / 255.0, 128.0 / 255.0, 1); }";

/// The native backends that can adopt: one whose export or adoption is still `Unsupported` (a stub)
/// is skipped with a note, any other error is a failure.
fn adoptable() -> Vec<Device> {
    let mut out = Vec::new();
    for d in devices() {
        match d.export_native().and_then(|n| unsafe { Device::adopt_native(&n) }) {
            Err(Error::Unsupported(m)) => eprintln!("skipped {}: {}", d.backend().name(), m),
            _ => out.push(d),
        }
    }
    out
}

fn run(device: &Device, src: &str, uav: &Resource, groups: (u32, u32)) {
    let shader = shaders::hlsl(src, "main", "cs_6_0");
    let c = device.create_compute(&shader, ComputeDesc { uav: &[uav], ..Default::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.dispatch(&c, groups.0, groups.1, 1, &[]).unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

/// As `run`, through a recorded list submitted twice (its body, then a settle tail).
fn run_recorded(device: &Device, src: &str, uav: &Resource) {
    let shader = shaders::hlsl(src, "main", "cs_6_0");
    let c = device.create_compute(&shader, ComputeDesc { uav: &[uav], ..Default::default() }).unwrap();
    let mut list = device.create_reusable_command_list().unwrap();
    list.dispatch(&c, 1, 1, 1, &[]).unwrap();
    let recorded = list.finish().unwrap();
    for _ in 0..2 {
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
    }
}

fn u32s(words: Vec<[u8; 4]>) -> Vec<u32> {
    words.into_iter().map(u32::from_le_bytes).collect()
}

fn pixels(device: &Device, t: &Texture) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(t.row_pitch(), t.info().width(), t.info().height(), 4).unwrap()
}

#[test]
fn buffer_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        assert_eq!(adopter.backend(), exporter.backend());
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false };
        let b = exporter.create_buffer(desc).unwrap();
        run(&exporter, FILL, &b, (1, 1));
        let native = b.export_native().unwrap();
        let a = unsafe { adopter.adopt_buffer(&native, desc) }.unwrap();
        // The adopter reads and writes what the exporter wrote, and the exporter sees it back.
        run(&adopter, DOUBLE, &a, (1, 1));
        run(&exporter, DOUBLE, &b, (1, 1));
        let words = u32s(words_of(&exporter, &b));
        assert_eq!(&words[..4], &[4, 16, 28, 40]);
        // The adopter reads the exporter's latest writes too.
        assert_eq!(&u32s(words_of(&adopter, &a))[..4], &[4, 16, 28, 40]);
        drop(a);
        clean(&adopter);
        clean(&exporter);
    }
}

#[test]
fn recorded_lists_on_both_sides() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false };
        let b = exporter.create_buffer(desc).unwrap();
        run(&exporter, FILL, &b, (1, 1));
        let a = unsafe { adopter.adopt_buffer(&b.export_native().unwrap(), desc) }.unwrap();
        // Recorded bodies with their settle tails, on each side: x4 then x4.
        run_recorded(&adopter, DOUBLE, &a);
        run_recorded(&exporter, DOUBLE, &b);
        assert_eq!(&u32s(words_of(&exporter, &b))[..4], &[16, 64, 112, 160]);
        drop(a);
        clean(&adopter);
        clean(&exporter);
    }
}

#[test]
fn texture_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let desc = TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM);
        let t = exporter.create_texture(desc).unwrap();
        let native = t.export_native().unwrap();
        let a = unsafe { adopter.adopt_texture(&native, desc) }.unwrap();
        run(&adopter, PAINT, &a, (2, 2));
        let p = pixels(&exporter, &t);
        assert_eq!(&p[..8], &[0, 0, 128, 255, 1, 0, 128, 255]);
        // And back: the adopter reads what it wrote through the exporter's image.
        assert_eq!(&pixels(&adopter, &a)[..8], &[0, 0, 128, 255, 1, 0, 128, 255]);
        drop(a);
        clean(&adopter);
        clean(&exporter);
    }
}

const BOTH: &str = "RWByteAddressBuffer b : register(u0); RWTexture2D<float4> t : register(u1); [numthreads(8, 8, 1)] void main(uint3 i : SV_DispatchThreadID) { if (i.y == 0) b.Store(i.x * 4, b.Load(i.x * 4) + 1); t[i.xy] = float4(1, 0, 0, 1); }";

/// Review I-1: a recorded list on the compute queue over an adopted buffer (a settle tail, under
/// the queue hold) and a fresh texture, while another thread drops buffers (each drop takes the
/// main queue's mutex, then the queue lock). Started together by a barrier; it must not hang.
#[test]
fn recorded_compute_lists_while_another_thread_drops_buffers() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    const ROUNDS: u32 = 16;
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false };
        let b = exporter.create_buffer(desc).unwrap();
        run(&exporter, FILL, &b, (1, 1));
        let a = unsafe { adopter.adopt_buffer(&b.export_native().unwrap(), desc) }.unwrap();
        let t = adopter.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let shader = shaders::hlsl(BOTH, "main", "cs_6_0");
        let c = adopter.create_compute(&shader, ComputeDesc { uav: &[&a, &t], ..Default::default() }).unwrap();
        let mut list = adopter.create_reusable_command_list_for(QueueKind::Compute).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                for _ in 0..ROUNDS {
                    drop(adopter.create_buffer(BufferDesc { size: 1024, ..Default::default() }).unwrap());
                }
            });
            start.wait();
            for _ in 0..ROUNDS {
                adopter.submit_recorded(&recorded).unwrap().wait().unwrap();
            }
        });
        // FILL wrote 1, 4, 7, 10; each round added 1.
        assert_eq!(&u32s(words_of(&exporter, &b))[..4], &[1 + ROUNDS, 4 + ROUNDS, 7 + ROUNDS, 10 + ROUNDS]);
        drop((recorded, c, t, a));
        clean(&adopter);
        clean(&exporter);
    }
}

/// Review m6: the exporter goes on after its adopter is gone, and the shared queue lock was
/// left free (a second submission, which takes it, completes).
#[test]
fn the_exporter_outlives_its_adopter() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for exporter in adoptable() {
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false };
        let b = exporter.create_buffer(desc).unwrap();
        run(&exporter, FILL, &b, (1, 1));
        {
            let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
            let a = unsafe { adopter.adopt_buffer(&b.export_native().unwrap(), desc) }.unwrap();
            run_recorded(&adopter, DOUBLE, &a);
            clean(&adopter);
        }
        run(&exporter, DOUBLE, &b, (1, 1));
        run(&exporter, DOUBLE, &b, (1, 1));
        assert_eq!(&u32s(words_of(&exporter, &b))[..4], &[16, 64, 112, 160]);
        clean(&exporter);
    }
}

/// Review m2: sparse descriptions are refused.
#[test]
fn sparse_adoption_is_refused() {
    for exporter in adoptable() {
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false };
        let b = exporter.create_buffer(desc).unwrap();
        let nb = b.export_native().unwrap();
        let t = exporter.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let nt = t.export_native().unwrap();
        let sparse_ok = adopter.capabilities().sparse;
        let rb = unsafe { adopter.adopt_buffer(&nb, BufferDesc { sparse: true, ..desc }) };
        let rt = unsafe { adopter.adopt_texture(&nt, TextureDesc { sparse: true, ..TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM) }) };
        for r in [rb.map(|_| ()), rt.map(|_| ())] {
            // Without sparse support the description itself is refused first.
            assert!(if sparse_ok { matches!(r, Err(Error::Unsupported(_))) } else { r.is_err() }, "{r:?}");
        }
    }
}

#[test]
fn adopted_devices_share_the_queue_lock() {
    for exporter in adoptable() {
        let n = exporter.export_native().unwrap();
        let adopter = unsafe { Device::adopt_native(&n) }.unwrap();
        let again = adopter.export_native().unwrap();
        assert_eq!(again.queue_lock.ctx, n.queue_lock.ctx);
        assert_eq!(again.handles, n.handles);
        assert_eq!(again.features, n.features);
        // The adopter has the exporter's capabilities: the features travel, they are not re-derived.
        assert_eq!(adopter.capabilities(), exporter.capabilities());
    }
}

#[test]
fn adopt_errors() {
    for exporter in adoptable() {
        let mut n = exporter.export_native().unwrap();
        n.queue_lock.lock = None;
        assert!(matches!(unsafe { Device::adopt_native(&n) }, Err(Error::Value(_))));
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let up = exporter.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, stride: 0, format: None, sparse: false, shared: false, index_only: false }).unwrap();
        let un = up.export_native().unwrap();
        let r = unsafe { adopter.adopt_buffer(&un, BufferDesc { size: 256, heap_type: HeapType::Upload, stride: 0, format: None, sparse: false, shared: false, index_only: false }) };
        match exporter.backend() {
            BackendKind::Vulkan => assert!(matches!(r, Err(Error::Unsupported(_)))),
            _ => assert!(r.is_ok()),
        }
    }
}

/// The adopter encodes H.264 from an NV12 picture the exporter filled, where the exporter's
/// device has an encoder (with the video queue requested: Vulkan opens it only then).
#[test]
fn video_encode_on_an_adopted_device() {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let backends = BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b));
    for exporter in backends.filter_map(|b| Device::pick_best(Device::discover_with(b, BackendOptions { video: true, ..Default::default() }).ok()?).ok()) {
        let (w, h) = (320, 240);
        let desc = VideoEncoderDesc { width: w, height: h, gop: 4, ..Default::default() };
        match exporter.create_video_encoder(desc) {
            Ok(_) => {}
            Err(Error::Unsupported(why)) => {
                println!("skipped: {:?}: {why}", exporter.backend());
                continue;
            }
            Err(e) => panic!("{:?}: {e}", exporter.backend()),
        }
        let adopter = unsafe { Device::adopt_native(&exporter.export_native().unwrap()) }.unwrap();
        let nv12 = exporter.create_texture(TextureDesc::d2(w, h, Format::NV12)).unwrap();
        for (plane, value) in [(Plane::Y, 90u8), (Plane::Uv, 128u8)] {
            let l = nv12.plane_layout(0, plane).unwrap();
            let staging = exporter.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
            staging.upload(&vec![value; l.size as usize], 0).unwrap();
            staging.copy_to(&nv12, &CopyRegion { dst_plane: plane, ..Default::default() }).unwrap();
        }
        let picture = unsafe { adopter.adopt_texture(&nv12.export_native().unwrap(), TextureDesc::d2(w, h, Format::NV12)) }.unwrap();
        // As many as the GPU may have encode queues (the exporter's are the adopter's too), all of
        // which one encoder never uses.
        let mut encoders = vec![adopter.create_video_encoder(desc).unwrap()];
        encoders.extend((1..4).map_while(|_| adopter.create_video_encoder(desc).ok()));
        for (frame, enc) in (0..3).flat_map(|f| encoders.iter().map(move |e| (f, e))) {
            let data = enc.encode(&picture).unwrap();
            assert!(data.len() > 4 && (data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])), "{:?}: frame {frame} is not Annex B", exporter.backend());
        }
        drop((encoders, picture));
        clean(&adopter);
    }
}
