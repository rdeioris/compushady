//! Shared resources: memory exported as an OS handle (`Resource::export_shared`) and imported
//! by a second device (`Device::import_buffer`, `Device::import_texture`), on the same backend
//! or from D3D12 into Vulkan. No copy: each side sees what the other wrote.
#[path = "debug_common/mod.rs"]
mod debug_common;

use compushady::*;
use debug_common::*;

const ADD: &str = "RWByteAddressBuffer b : register(u0); [numthreads(1, 1, 1)] void main() { for (uint i = 0; i < 64; i++) b.Store(i * 4, b.Load(i * 4) + 1000); }";
const PAINT: &str = "RWTexture2D<float4> t : register(u0); [numthreads(8, 8, 1)] void main(uint3 i : SV_DispatchThreadID) { t[i.xy] = float4(i.x / 255.0, i.y / 255.0, 128.0 / 255.0, 1); }";

/// Devices that share memory; the others must refuse a shared buffer.
fn sharing() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            let shared = d.capabilities().shared_memory;
            if !shared {
                let r = d.create_buffer(BufferDesc { size: 256, shared: true, ..Default::default() });
                assert!(matches!(r, Err(Error::Unsupported(_))), "{:?}", d.backend());
                println!("skipped {}: no shared memory", d.backend().name());
            }
            shared
        })
        .collect()
}

/// Every exporter with every importer (a second device of each backend).
fn pairs() -> Vec<(Device, Device)> {
    let (exporters, importers) = (sharing(), sharing());
    exporters.iter().flat_map(|e| importers.iter().map(move |i| (e.clone(), i.clone()))).collect()
}

/// Whether `importer` takes the handles `exporter` makes: its own backend's, and D3D12's on
/// Vulkan.
fn takes(exporter: &Device, importer: &Device) -> bool {
    exporter.backend() == importer.backend() || (exporter.backend(), importer.backend()) == (BackendKind::D3D12, BackendKind::Vulkan)
}

fn run(device: &Device, src: &str, uav: &Resource, groups: (u32, u32)) {
    let shader = shaders::hlsl(src, "main", "cs_6_0");
    let c = device.create_compute(&shader, ComputeDesc { uav: &[uav], ..Default::default() }).unwrap();
    c.dispatch(groups.0, groups.1, 1, &[]).unwrap();
}

fn write(device: &Device, buffer: &Buffer, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let up = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload(&bytes, 0).unwrap();
    up.copy_to(buffer, &CopyRegion::default()).unwrap();
}

fn read(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn pixels(device: &Device, t: &Texture) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(t.row_pitch(), t.info().width(), t.info().height(), 4).unwrap()
}

#[test]
fn export_describes_the_memory() {
    for device in sharing() {
        let b = device.backend();
        let buffer = device.create_buffer(BufferDesc { size: 1000, shared: true, ..Default::default() }).unwrap();
        let s = buffer.export_shared().unwrap();
        assert_eq!((s.version, s.dimension, s.offset, s.dedicated, s.resource_size), (SHARED_VERSION, 0, 0, 1, 1000), "{b:?}");
        assert!(s.size >= 1000 && s.size == buffer.heap_size() && s.handle != 0, "{b:?}: {s:?}");
        match b {
            BackendKind::D3D12 => assert_eq!((s.handle_type, s.memory_type), (SHARED_HANDLE_D3D12_RESOURCE, u32::MAX)),
            _ if cfg!(windows) => assert_eq!(s.handle_type, SHARED_HANDLE_OPAQUE_WIN32),
            _ => assert_eq!(s.handle_type, SHARED_HANDLE_OPAQUE_FD),
        }
        // Every export is a handle of its own.
        let again = buffer.export_shared().unwrap();
        assert_ne!(again.handle, s.handle, "{b:?}");
        unsafe { again.close() }.unwrap();
        unsafe { s.close() }.unwrap();

        let desc = TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM).with_mips(3).with_shared(true);
        let texture = device.create_texture(desc).unwrap();
        let s = texture.export_shared().unwrap();
        assert_eq!((s.dimension, s.format, s.width, s.height, s.depth, s.slices, s.mips, s.mutable_format), (2, Format::R8G8B8A8_UNORM.0, 64, 32, 1, 1, 3, 0), "{b:?}");
        assert!(s.size >= 64 * 32 * 4 && s.resource_size == texture.size(), "{b:?}: {s:?}");
        unsafe { s.close() }.unwrap();
        clean(&device);
    }
}

#[test]
fn what_is_not_shared_is_refused() {
    for device in sharing() {
        let b = device.backend();
        let unsupported = |r: Result<Resource>| assert!(matches!(r, Err(Error::Unsupported(_))), "{b:?}: {:?}", r.err());
        unsupported(device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, shared: true, ..Default::default() }));
        unsupported(device.create_buffer(BufferDesc { size: 65536, sparse: true, shared: true, ..Default::default() }));
        let heap = device.create_heap(HeapType::Default, 1 << 20).unwrap();
        unsupported(device.create_buffer_placed(BufferDesc { size: 256, shared: true, ..Default::default() }, Some((&heap, 0))));
        unsupported(device.create_texture(TextureDesc::d2(16, 16, Format::D32_FLOAT).with_shared(true)));
        // Only what was created shared exports, and never a view of it.
        let plain = device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
        assert!(matches!(plain.export_shared(), Err(Error::Value(_))), "{b:?}");
        let shared = device.create_buffer(BufferDesc { size: 512, shared: true, ..Default::default() }).unwrap();
        let view = shared.buffer_view(&BufferViewDesc { offset: 256, size: 256, ..Default::default() }).unwrap();
        assert!(matches!(view.export_shared(), Err(Error::Unsupported(_))), "{b:?}");
        // A buffer is not imported as a texture, nor a newer layout at all.
        let s = shared.export_shared().unwrap();
        let t = unsafe { device.import_texture(&s, TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)) };
        assert!(matches!(t, Err(Error::Value(_))), "{b:?}");
        let newer = SharedMemory { version: SHARED_VERSION + 1, ..s };
        unsupported(unsafe { device.import_buffer(&newer, BufferDesc { size: 512, ..Default::default() }) });
        unsafe { s.close() }.unwrap();
        clean(&device);
    }
}

#[test]
fn buffer_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for (exporter, importer) in pairs() {
        let pair = format!("{} -> {}", exporter.backend().name(), importer.backend().name());
        let desc = BufferDesc { size: 256, shared: true, ..Default::default() };
        let buffer = exporter.create_buffer(desc).unwrap();
        let words: Vec<u32> = (0..64).collect();
        write(&exporter, &buffer, &words);
        let shared = buffer.export_shared().unwrap();
        let imported = unsafe { importer.import_buffer(&shared, desc) };
        if !takes(&exporter, &importer) {
            assert!(matches!(imported, Err(Error::Unsupported(_))), "{pair}: {:?}", imported.err());
            unsafe { shared.close() }.unwrap();
            println!("{pair}: refused, as it should be");
            continue;
        }
        let imported = imported.unwrap_or_else(|e| panic!("{pair}: {e}"));
        // File descriptors are the importer's once imported.
        if shared.handle_type != SHARED_HANDLE_OPAQUE_FD {
            unsafe { shared.close() }.unwrap();
        }
        // The importer reads what the exporter wrote...
        assert_eq!(read(&importer, &imported), words, "{pair}");
        // ...and the exporter what a shader of the importer wrote into the same memory.
        run(&importer, ADD, &imported, (1, 1));
        let added: Vec<u32> = (1000..1064).collect();
        assert_eq!(read(&exporter, &buffer), added, "{pair}");
        // Once more the other way, so neither side kept a private copy.
        run(&exporter, ADD, &buffer, (1, 1));
        assert_eq!(read(&importer, &imported)[..2], [2000, 2001], "{pair}");
        // The memory lives as long as either side.
        drop(buffer);
        assert_eq!(read(&importer, &imported)[63], 2063, "{pair}");
        println!("{pair}: shared 256 bytes");
        drop(imported);
        clean(&exporter);
        clean(&importer);
    }
}

#[test]
fn texture_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for (exporter, importer) in pairs().into_iter().filter(|(e, i)| takes(e, i)) {
        let pair = format!("{} -> {}", exporter.backend().name(), importer.backend().name());
        let desc = TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_shared(true);
        let texture = exporter.create_texture(desc).unwrap();
        // The exporter fills it with a gradient before it is shared.
        let up = exporter.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let gradient: Vec<u8> = (0..16 * 16 * 4).map(|i| (i % 251) as u8).collect();
        up.upload2d(&gradient, texture.row_pitch(), 16, 16, 4).unwrap();
        up.copy_to(&texture, &CopyRegion::default()).unwrap();
        let shared = texture.export_shared().unwrap();
        let imported = unsafe { importer.import_texture(&shared, desc) }.unwrap_or_else(|e| panic!("{pair}: {e}"));
        if shared.handle_type != SHARED_HANDLE_OPAQUE_FD {
            unsafe { shared.close() }.unwrap();
        }
        assert_eq!(pixels(&importer, &imported), gradient, "{pair}: the import kept the contents");
        run(&importer, PAINT, &imported, (2, 2));
        let painted = pixels(&exporter, &texture);
        assert_eq!(&painted[..8], &[0, 0, 128, 255, 1, 0, 128, 255], "{pair}");
        assert_eq!(&painted[(16 * 15 + 15) * 4..], &[15, 15, 128, 255], "{pair}");
        assert_eq!(pixels(&importer, &imported), painted, "{pair}");
        println!("{pair}: shared a 16x16 texture");
        drop(imported);
        clean(&exporter);
        clean(&importer);
    }
}

/// A size mismatch is refused, not read out of bounds.
#[test]
fn imports_check_what_they_can() {
    for device in sharing() {
        let b = device.backend();
        let small = device.create_buffer(BufferDesc { size: 256, shared: true, ..Default::default() }).unwrap();
        let shared = small.export_shared().unwrap();
        let big = unsafe { device.import_buffer(&shared, BufferDesc { size: 1 << 24, ..Default::default() }) };
        assert!(big.is_err(), "{b:?}: a 16 MiB buffer over 256 shared bytes");
        // A refused import leaves the handle with the caller.
        unsafe { shared.close() }.unwrap();
        clean(&device);
    }
}
