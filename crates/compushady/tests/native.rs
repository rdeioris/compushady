//! Native device and resource adoption (spec 2026-12-08-native-adopt): an exporter and an
//! adopter Device over one native device, in one process.

mod debug_common;
use compushady::*;
use debug_common::*;

const FILL: &str = "RWByteAddressBuffer b : register(u0); [numthreads(64, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { b.Store(t.x * 4, t.x * 3 + 1); }";
const DOUBLE: &str = "RWByteAddressBuffer b : register(u0); [numthreads(64, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { b.Store(t.x * 4, b.Load(t.x * 4) * 2); }";
const PAINT: &str = "RWTexture2D<float4> t : register(u0); [numthreads(8, 8, 1)] void main(uint3 i : SV_DispatchThreadID) { t[i.xy] = float4(i.x / 255.0, i.y / 255.0, 128.0 / 255.0, 1); }";

fn adoptable() -> Vec<Device> {
    devices().into_iter().filter(|d| d.backend() != BackendKind::Wgpu).collect()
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
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false };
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
        let desc = BufferDesc { size: 256, heap_type: HeapType::Default, stride: 0, format: None, sparse: false };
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
        let up = exporter.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, stride: 0, format: None, sparse: false }).unwrap();
        let un = up.export_native().unwrap();
        let r = unsafe { adopter.adopt_buffer(&un, BufferDesc { size: 256, heap_type: HeapType::Upload, stride: 0, format: None, sparse: false }) };
        match exporter.backend() {
            BackendKind::Vulkan => assert!(matches!(r, Err(Error::Unsupported(_)))),
            _ => assert!(r.is_ok()),
        }
    }
}

#[test]
fn wgpu_refuses() {
    for d in devices().into_iter().filter(|d| d.backend() == BackendKind::Wgpu) {
        assert!(matches!(d.export_native(), Err(Error::Unsupported(_))));
    }
}
