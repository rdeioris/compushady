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
        unsupported(device.create_texture(TextureDesc::d2(16, 16, Format::NV12).with_shared(true)));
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

const READ_DEPTH: &str = "Texture2D<float> d : register(t0); RWStructuredBuffer<float> o : register(u0); [numthreads(16, 16, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.y * 16 + i.x] = d.Load(int3(i.xy, 0)); }";
const READ_STENCIL: &str = "Texture2D<uint> s : register(t0); RWStructuredBuffer<float> o : register(u0); [numthreads(16, 16, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.y * 16 + i.x] = (float)s.Load(int3(i.xy, 0)); }";

/// The 256 texels of a 16x16 depth (or stencil) plane, read by a shader of `device`.
fn sample_plane(device: &Device, t: &Texture, plane: Plane) -> Vec<f32> {
    let view = t.view(&ViewDesc::new().with_plane(plane)).unwrap();
    let out = device.create_buffer(BufferDesc { size: 1024, stride: 4, ..Default::default() }).unwrap();
    let src = if plane == Plane::Stencil { READ_STENCIL } else { READ_DEPTH };
    let shader = shaders::hlsl(src, "main", "cs_6_0");
    device.create_compute(&shader, ComputeDesc { srv: &[&view], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
    read(device, &out).into_iter().map(f32::from_bits).collect()
}

fn clear_depth(device: &Device, t: &Texture, depth: f32, stencil: u8) {
    let mut list = device.create_command_list().unwrap();
    let stencil = if t.info().texture.is_some_and(|d| d.format.has_stencil()) { Load::Clear(stencil) } else { Load::DontCare };
    list.begin_render(&RenderPassDesc { color: &[], depth: Some(DepthTarget { view: t, load: Load::Clear(depth), store: true, stencil, resolve: None }) }).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

/// Depth textures shared between devices and APIs: the exporter writes known depth (a
/// render-pass clear, then an uploaded gradient where the format copies from buffers), the
/// importer samples it, then renders into it and the exporter samples that.
#[test]
fn depth_round_trip() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    let mut done = 0;
    for (exporter, importer) in pairs().into_iter().filter(|(e, i)| takes(e, i)) {
        let pair = format!("{} -> {}", exporter.backend().name(), importer.backend().name());
        for format in [Format::D16_UNORM, Format::D32_FLOAT, Format::D24_UNORM_S8_UINT, Format::D32_FLOAT_S8X24_UINT] {
            let usable = |d: &Device| {
                let c = d.format_caps(format);
                c.depth && c.sampled && d.capabilities().rasterizer
            };
            if !usable(&exporter) || !usable(&importer) {
                println!("{pair}: skipped {format:?}");
                continue;
            }
            let tolerance = match format {
                Format::D16_UNORM => 1.0 / 65535.0,
                Format::D24_UNORM_S8_UINT => 1.0 / 16777215.0,
                _ => 0.0,
            };
            let close = |got: &[f32], want: &dyn Fn(usize) -> f32, what: &str| {
                for (i, g) in got.iter().enumerate() {
                    assert!((g - want(i)).abs() <= tolerance * 1.01, "{pair} {format:?} {what}: texel {i} is {g}, not {}", want(i));
                }
            };
            let desc = TextureDesc::d2(16, 16, format).with_shared(true);
            let texture = exporter.create_texture(desc).unwrap();
            clear_depth(&exporter, &texture, 0.25, 5);
            // Single-plane depth: a gradient uploaded into it (exactly representable in D16).
            let gradient = |i: usize| i as f32 / 256.0;
            let uploaded = !format.has_stencil() && exporter.format_caps(format).copy && importer.format_caps(format).copy;
            if uploaded {
                let l = texture.plane_layout(0, Plane::All).unwrap();
                let texels: Vec<u8> = (0..256)
                    .flat_map(|i| if format == Format::D16_UNORM { ((i * 256) as u16).to_le_bytes().to_vec() } else { gradient(i).to_le_bytes().to_vec() })
                    .collect();
                let up = exporter.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
                up.upload2d(&texels, l.row_pitch, 16, 16, l.block_size).unwrap();
                up.copy_to(&texture, &CopyRegion::default()).unwrap();
            }
            let want_first: &dyn Fn(usize) -> f32 = match (uploaded, format) {
                (true, Format::D16_UNORM) => &|i| (i * 256) as f32 / 65535.0,
                (true, _) => &gradient,
                _ => &|_| 0.25,
            };
            let shared = texture.export_shared().unwrap();
            assert_eq!(shared.format, format.0, "{pair}");
            let imported = unsafe { importer.import_texture(&shared, desc) }.unwrap_or_else(|e| panic!("{pair} {format:?}: {e}"));
            if shared.handle_type != SHARED_HANDLE_OPAQUE_FD {
                unsafe { shared.close() }.unwrap();
            }
            close(&sample_plane(&importer, &imported, Plane::Depth), want_first, "imported depth");
            if format.has_stencil() {
                assert!(sample_plane(&importer, &imported, Plane::Stencil).iter().all(|s| *s == 5.0), "{pair} {format:?}: imported stencil");
            }
            // And back: the importer renders, the exporter samples.
            clear_depth(&importer, &imported, 0.75, 9);
            close(&sample_plane(&exporter, &texture, Plane::Depth), &|_| 0.75, "depth written by the importer");
            if format.has_stencil() {
                assert!(sample_plane(&exporter, &texture, Plane::Stencil).iter().all(|s| *s == 9.0), "{pair} {format:?}: stencil written by the importer");
            }
            println!("{pair}: shared {format:?}{}", if uploaded { " (uploaded gradient)" } else { "" });
            done += 1;
            drop(imported);
        }
        clean(&exporter);
        clean(&importer);
    }
    println!("{done} depth textures shared");
}

/// A D3D11 device on the GPU of `device` (by LUID), as an OpenXR runtime's hub would have.
#[cfg(windows)]
pub fn d3d11_on(device: &Device) -> Option<(windows::Win32::Graphics::Direct3D11::ID3D11Device, windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext)> {
    use windows::Win32::Foundation::{HMODULE, LUID};
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::*;
    let l = device.info().luid?;
    let luid = LUID { LowPart: u32::from_le_bytes(l[..4].try_into().unwrap()), HighPart: i32::from_le_bytes(l[4..].try_into().unwrap()) };
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1() }.ok()?;
    let adapter: IDXGIAdapter = unsafe { factory.EnumAdapterByLuid(luid) }.ok()?;
    let (mut d, mut c) = (None, None);
    unsafe { D3D11CreateDevice(&adapter, D3D_DRIVER_TYPE_UNKNOWN, HMODULE::default(), D3D11_CREATE_DEVICE_FLAG(0), Some(&[D3D_FEATURE_LEVEL_11_1]), D3D11_SDK_VERSION, Some(&mut d), None, Some(&mut c)) }.ok()?;
    Some((d?, c?))
}

/// Wait until the D3D11 context has run everything submitted so far.
#[cfg(windows)]
pub fn d3d11_finish(d: &windows::Win32::Graphics::Direct3D11::ID3D11Device, c: &windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext) {
    use windows::Win32::Graphics::Direct3D11::*;
    let mut q = None;
    unsafe { d.CreateQuery(&D3D11_QUERY_DESC { Query: D3D11_QUERY_EVENT, MiscFlags: 0 }, Some(&mut q)) }.unwrap();
    let q = q.unwrap();
    unsafe { c.End(&q) };
    let start = std::time::Instant::now();
    let mut done = 0i32;
    while unsafe { c.GetData(&q, Some(&mut done as *mut i32 as *mut _), 4, 0) }.is_err() || done == 0 {
        assert!(start.elapsed().as_secs() < 10, "D3D11 did not finish");
        std::thread::yield_now();
    }
}

/// XRMimic's case: a D3D11 device (the hub) shares a depth texture by NT handle; compushady
/// imports it on D3D12 (and on Vulkan where the driver takes D3D11 textures) and samples it.
#[cfg(windows)]
#[test]
fn d3d11_depth_import() {
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    let mut done = 0;
    for device in sharing().into_iter().filter(|d| matches!(d.backend(), BackendKind::D3D12 | BackendKind::Vulkan)) {
        let b = device.backend();
        let Some((d11, ctx)) = d3d11_on(&device) else {
            println!("{b:?}: skipped (no D3D11 device on its GPU)");
            continue;
        };
        // (format, resource format, DSV format)
        for (format, typeless, dsv) in [(Format::D16_UNORM, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_D16_UNORM), (Format::D32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_D32_FLOAT), (Format::D24_UNORM_S8_UINT, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT), (Format::D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT)] {
            let caps = device.format_caps(format);
            if !(caps.depth && caps.sampled) {
                continue;
            }
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 16,
                Height: 16,
                MipLevels: 1,
                ArraySize: 1,
                Format: typeless,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_DEPTH_STENCIL.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
                CPUAccessFlags: 0,
                MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
            };
            let mut t = None;
            // D3D11 shares no depth-stencil formats (E_INVALIDARG on NVIDIA and WARP).
            if let Err(e) = unsafe { d11.CreateTexture2D(&desc, None, Some(&mut t)) } {
                assert!(format.has_stencil(), "D3D11 shared {format:?}: {e}");
                println!("{b:?}: D3D11 cannot share {format:?} ({e})");
                continue;
            }
            let t = t.unwrap();
            let mut view = None;
            let vdesc = D3D11_DEPTH_STENCIL_VIEW_DESC { Format: dsv, ViewDimension: D3D11_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
            unsafe { d11.CreateDepthStencilView(&t, Some(&vdesc), Some(&mut view)) }.unwrap();
            unsafe { ctx.ClearDepthStencilView(view.as_ref().unwrap(), (D3D11_CLEAR_DEPTH.0 | D3D11_CLEAR_STENCIL.0) as u32, 0.375, 6) };
            d3d11_finish(&d11, &ctx);
            let handle = unsafe { t.cast::<IDXGIResource1>().unwrap().CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, windows::core::PCWSTR::null()) }.unwrap();
            let tdesc = TextureDesc::d2(16, 16, format);
            // The size an importer needs: that of the same texture here.
            let size = device.create_texture(tdesc).unwrap().heap_size();
            let shared = SharedMemory { version: SHARED_VERSION, handle_type: SHARED_HANDLE_D3D11_TEXTURE, handle: handle.0 as usize as u64, size, dedicated: 1, memory_type: u32::MAX, dimension: 2, format: format.0, width: 16, height: 16, depth: 1, slices: 1, mips: 1, ..Default::default() };
            let imported = unsafe { device.import_texture(&shared, tdesc) };
            unsafe { shared.close() }.unwrap();
            let imported = match imported {
                Ok(t) => t,
                Err(Error::Unsupported(e)) | Err(Error::Value(e)) if b == BackendKind::Vulkan => {
                    println!("{b:?}: {format:?} from D3D11 not imported ({e})");
                    continue;
                }
                Err(e) => panic!("{b:?} {format:?} from D3D11: {e}"),
            };
            let depth = sample_plane(&device, &imported, Plane::Depth);
            let tolerance = if format == Format::D16_UNORM { 1.0 / 65535.0 } else { 1.0 / 16777215.0 };
            assert!(depth.iter().all(|v| (v - 0.375).abs() <= tolerance), "{b:?} {format:?}: {:?}", &depth[..4]);
            if format.has_stencil() {
                assert!(sample_plane(&device, &imported, Plane::Stencil).iter().all(|s| *s == 6.0), "{b:?} {format:?}: stencil");
            }
            println!("{b:?}: imported a D3D11 {format:?} texture");
            done += 1;
            drop(imported);
        }
        clean(&device);
    }
    println!("{done} D3D11 depth textures imported");
}

/// Metal imports an IOSurface (what a macOS compositor or OpenXR runtime hands over) as a 2D
/// texture: it reads the pixels the CPU wrote, and the CPU sees what a shader wrote.
#[cfg(target_os = "macos")]
#[test]
fn iosurface_import() {
    use objc2_core_foundation::{CFDictionary, CFNumber, CFString, CFType};
    use objc2_io_surface::*;
    let Some(device) = devices().into_iter().find(|d| d.backend() == BackendKind::Metal) else {
        println!("skipped: no Metal device");
        return;
    };
    let (w, h) = (16u32, 8u32);
    let keys: [&CFString; 4] = unsafe { [kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfacePixelFormat] };
    let values = [CFNumber::new_i32(w as i32), CFNumber::new_i32(h as i32), CFNumber::new_i32(4), CFNumber::new_i32(0x4247_5241)]; // 'BGRA'
    let values: Vec<&CFType> = values.iter().map(|v| v.as_ref()).collect();
    let props = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
    let surface = unsafe { IOSurfaceRef::new(props.as_opaque()) }.expect("IOSurface");
    let pitch = surface.bytes_per_row();
    unsafe { surface.lock(IOSurfaceLockOptions(0), std::ptr::null_mut()) };
    let base = surface.base_address().as_ptr() as *mut u8;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p = unsafe { base.add(y * pitch + x * 4) };
            unsafe { std::ptr::copy_nonoverlapping([x as u8, y as u8, 7, 255].as_ptr(), p, 4) };
        }
    }
    unsafe { surface.unlock(IOSurfaceLockOptions(0), std::ptr::null_mut()) };
    let tdesc = TextureDesc::d2(w, h, Format::B8G8R8A8_UNORM);
    let shared = SharedMemory { version: SHARED_VERSION, handle_type: SHARED_HANDLE_IOSURFACE, handle: objc2_core_foundation::CFRetained::as_ptr(&surface).as_ptr() as usize as u64, size: surface.alloc_size() as u64, dedicated: 1, memory_type: u32::MAX, dimension: 2, format: Format::B8G8R8A8_UNORM.0, width: w, height: h, depth: 1, slices: 1, mips: 1, ..Default::default() };
    let texture = unsafe { device.import_texture(&shared, tdesc) }.unwrap();
    let px = pixels(&device, &texture);
    assert_eq!(&px[..8], &[0, 0, 7, 255, 1, 0, 7, 255]);
    assert_eq!(&px[px.len() - 4..], &[15, 7, 7, 255]);
    // A wrong size is refused.
    assert!(matches!(unsafe { device.import_texture(&shared, TextureDesc::d2(w * 2, h, Format::B8G8R8A8_UNORM)) }, Err(Error::Value(_))));
    // The shader's write reaches the IOSurface.
    if shaders::dxc::available() && device.format_caps(Format::B8G8R8A8_UNORM).storage {
        run(&device, PAINT, &texture, (2, 1));
        device.wait_idle().unwrap();
        unsafe { surface.lock(IOSurfaceLockOptions(1), std::ptr::null_mut()) }; // read only
        let first = unsafe { std::slice::from_raw_parts(surface.base_address().as_ptr() as *const u8, 8) }.to_vec();
        unsafe { surface.unlock(IOSurfaceLockOptions(1), std::ptr::null_mut()) };
        // PAINT writes (x, y, 128, 255) as RGBA: BGRA in memory.
        assert_eq!(first, [128, 0, 0, 255, 128, 0, 1, 255]);
    }
    println!("Metal: imported a {w}x{h} IOSurface");
    drop(texture);
    clean(&device);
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
