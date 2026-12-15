//! Shared timeline fences (`Device::create_shared_fence`, `Device::import_fence`): one device
//! exports a fence, another imports it, and their queues wait for and signal its values on the
//! GPU. On Windows also a D3D11 device's fence, the case of an OpenXR runtime's D3D11 hub.
#[path = "debug_common/mod.rs"]
mod debug_common;

use std::time::{Duration, Instant};

use compushady::*;
use debug_common::*;

/// Devices with shared fences; the others must refuse one.
fn sharing() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            let shared = d.capabilities().shared_fences;
            if !shared {
                assert!(matches!(d.create_shared_fence(0), Err(Error::Unsupported(_))), "{:?}", d.backend());
                println!("skipped {}: no shared fences", d.backend().name());
            }
            shared
        })
        .collect()
}

/// Wait for `fence` at most 10 s.
fn finish(fence: &Fence, what: &str) {
    let start = Instant::now();
    while !fence.is_done() {
        assert!(start.elapsed() < Duration::from_secs(10), "{what}: the GPU never got past the wait");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A copy on the main queue of `device` that runs only once its earlier waits are met; the
/// buffer it fills holds `word`.
fn queued_copy(device: &Device, word: u32) -> (Fence, Buffer) {
    let up = device.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload(&word.to_le_bytes(), 0).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let mut list = device.create_command_list().unwrap();
    list.copy(&up, &rb, &CopyRegion::default()).unwrap();
    (device.queue(QueueKind::Main).submit(list).unwrap(), rb)
}

#[test]
fn cpu_values() {
    for device in sharing() {
        let f = device.create_shared_fence(3).unwrap();
        assert_eq!(f.value().unwrap(), 3);
        f.signal(7).unwrap();
        assert_eq!(f.value().unwrap(), 7);
        assert!(f.wait(7, Some(Duration::ZERO)).unwrap());
        let start = Instant::now();
        assert!(!f.wait(8, Some(Duration::from_millis(50))).unwrap(), "{:?}", device.backend());
        assert!(start.elapsed() >= Duration::from_millis(40));
        // A queue signal after the work so far, seen by the CPU.
        device.queue(QueueKind::Main).signal_shared(&f, 9).unwrap();
        assert!(f.wait(9, Some(Duration::from_secs(10))).unwrap());
        let shared = f.export_shared().unwrap();
        assert_eq!(shared.version, SHARED_FENCE_VERSION);
        println!("{:?}: exports handle type {:#x}", device.backend(), shared.handle_type);
        unsafe { shared.close() }.unwrap();
        // Another device's fence is refused.
        if let Some(other) = devices().into_iter().find(|d| d.backend() == device.backend()) {
            assert!(matches!(other.queue(QueueKind::Main).wait_shared(&f, 1), Err(Error::Value(_))));
        }
        drop(f);
        clean(&device);
    }
}

/// An object dropped while a queue waits on the GPU for a value the CPU signals only later:
/// its destructor must not wait for that queue's work behind the wait (Vulkan waited for the
/// queue to go idle, a deadlock: the Python suite hung, or crashed in the validation layer,
/// when a submit freed earlier work's buffers between `wait_shared` and the signal).
#[test]
fn drop_while_a_queue_waits_for_the_cpu() {
    for device in sharing() {
        let backend = device.backend();
        let f = device.create_shared_fence(0).unwrap();
        let buffer = device.create_buffer(BufferDesc { size: 256, ..Default::default() }).unwrap();
        device.queue(QueueKind::Main).wait_shared(&f, 1).unwrap();
        let (fence, rb) = queued_copy(&device, 0x5678);
        let (dropped, done) = std::sync::mpsc::channel();
        let dropper = std::thread::spawn(move || {
            drop(buffer);
            dropped.send(()).unwrap();
        });
        let returned = done.recv_timeout(Duration::from_secs(10)).is_ok();
        f.signal(1).unwrap();
        dropper.join().unwrap();
        assert!(returned, "{backend:?}: a buffer's drop waited for the work behind a shared-fence wait");
        finish(&fence, backend.name());
        assert_eq!(rb.readback(4, 0).unwrap(), 0x5678u32.to_le_bytes(), "{backend:?}");
        drop(f);
        clean(&device);
    }
}

/// Every exporter with every importer: the importer's queue waits on the GPU for the
/// exporter's value, then signals one the exporter waits for.
#[test]
fn fence_round_trip() {
    let (exporters, importers) = (sharing(), sharing());
    let mut done = 0;
    for exporter in &exporters {
        for importer in &importers {
            let pair = format!("{} -> {}", exporter.backend().name(), importer.backend().name());
            let f = exporter.create_shared_fence(0).unwrap();
            let shared = f.export_shared().unwrap();
            let imported = unsafe { importer.import_fence(&shared) };
            let g = match imported {
                Ok(g) => g,
                Err(Error::Unsupported(e)) => {
                    unsafe { shared.close() }.unwrap();
                    println!("{pair}: not imported ({e})");
                    continue;
                }
                Err(e) => panic!("{pair}: {e}"),
            };
            if shared.handle_type != SHARED_FENCE_OPAQUE_FD {
                unsafe { shared.close() }.unwrap();
            }
            f.signal(1).unwrap();
            assert_eq!(g.value().unwrap(), 1, "{pair}");
            // The importer's work waits on the GPU for value 5.
            let main = importer.queue(QueueKind::Main);
            main.wait_shared(&g, 5).unwrap();
            let (fence, rb) = queued_copy(importer, 0x1234);
            std::thread::sleep(Duration::from_millis(100));
            assert!(!fence.is_done(), "{pair}: the copy ran before the fence reached 5");
            f.signal(5).unwrap();
            finish(&fence, &pair);
            assert_eq!(rb.readback(4, 0).unwrap(), 0x1234u32.to_le_bytes(), "{pair}");
            // And the exporter sees the importer's GPU signal.
            main.signal_shared(&g, 6).unwrap();
            assert!(f.wait(6, Some(Duration::from_secs(10))).unwrap(), "{pair}");
            // Vulkan: a CPU signal must follow the completion of the queue's (seen there).
            assert!(g.wait(6, Some(Duration::from_secs(10))).unwrap(), "{pair}");
            // The exporter's queue waits for the importer's CPU signal, the other way.
            exporter.queue(QueueKind::Main).wait_shared(&f, 8).unwrap();
            let (fence, _rb) = queued_copy(exporter, 1);
            std::thread::sleep(Duration::from_millis(50));
            assert!(!fence.is_done(), "{pair}: the exporter's copy ran before 8");
            g.signal(8).unwrap();
            finish(&fence, &pair);
            println!("{pair}: shared a fence");
            done += 1;
            drop((g, f));
            clean(exporter);
            clean(importer);
        }
    }
    println!("{done} pairs shared a fence");
}

/// XRMimic's hub: a D3D11 device writes a shared texture and signals a shared D3D11 fence;
/// compushady imports both, its queue waits for the value on the GPU, and the copy it runs next
/// reads what D3D11 wrote.
#[cfg(windows)]
#[test]
fn d3d11_fence() {
    use windows::Win32::Graphics::Direct3D11::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;
    let mut done = 0;
    for device in sharing().into_iter().filter(|d| matches!(d.backend(), BackendKind::D3D12 | BackendKind::Vulkan)) {
        let b = device.backend();
        let Some((d11, ctx)) = d3d11_on(&device) else {
            println!("{b:?}: skipped (no D3D11 device on its GPU)");
            continue;
        };
        let (Ok(dev5), Ok(ctx4)) = (d11.cast::<ID3D11Device5>(), ctx.cast::<ID3D11DeviceContext4>()) else {
            println!("{b:?}: skipped (no D3D11 fences)");
            continue;
        };
        let (w, h) = (64u32, 32u32);
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
        };
        let mut tex = None;
        unsafe { d11.CreateTexture2D(&desc, None, Some(&mut tex)) }.unwrap();
        let tex = tex.unwrap();
        let handle = unsafe { tex.cast::<IDXGIResource1>().unwrap().CreateSharedHandle(None, (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0, windows::core::PCWSTR::null()) }.unwrap();
        let mut fence: Option<ID3D11Fence> = None;
        unsafe { dev5.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence) }.unwrap();
        let fence = fence.unwrap();
        let fence_handle = unsafe { fence.CreateSharedHandle(None, 0x1000_0000, windows::core::PCWSTR::null()) }.unwrap();

        let tdesc = TextureDesc::d2(w, h, Format::R8G8B8A8_UNORM);
        let size = device.create_texture(tdesc).unwrap().heap_size();
        let shared = SharedMemory { version: SHARED_VERSION, handle_type: SHARED_HANDLE_D3D11_TEXTURE, handle: handle.0 as usize as u64, size, dedicated: 1, memory_type: u32::MAX, dimension: 2, format: Format::R8G8B8A8_UNORM.0, width: w, height: h, depth: 1, slices: 1, mips: 1, ..Default::default() };
        let texture = unsafe { device.import_texture(&shared, tdesc) };
        unsafe { shared.close() }.unwrap();
        let sf = SharedFence { version: SHARED_FENCE_VERSION, handle_type: SHARED_FENCE_D3D12_FENCE, handle: fence_handle.0 as usize as u64 };
        let timeline = unsafe { device.import_fence(&sf) };
        unsafe { sf.close() }.unwrap();
        let (texture, timeline) = match (texture, timeline) {
            (Ok(t), Ok(f)) => (t, f),
            (Err(e), _) | (_, Err(e)) if b == BackendKind::Vulkan && matches!(e, Error::Unsupported(_)) => {
                println!("{b:?}: D3D11 objects not imported ({e})");
                continue;
            }
            (Err(e), _) | (_, Err(e)) => panic!("{b:?}: {e}"),
        };
        let main = device.queue(QueueKind::Main);
        let mut rtv = None;
        unsafe { d11.CreateRenderTargetView(&tex, None, Some(&mut rtv)) }.unwrap();
        let rb = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for (round, colour) in [[1.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]].iter().enumerate() {
            // D3D11 signals the odd values, compushady the even ones.
            let value = 2 * round as u64 + 1;
            // compushady first: its copy waits on the GPU for D3D11's write.
            main.wait_shared(&timeline, value).unwrap();
            let mut list = device.create_command_list().unwrap();
            list.copy(&texture, &rb, &CopyRegion::default()).unwrap();
            let copied = main.submit(list).unwrap();
            std::thread::sleep(Duration::from_millis(30));
            assert!(!copied.is_done(), "{b:?} round {round}: the copy ran before D3D11 signalled");
            unsafe {
                ctx.ClearRenderTargetView(rtv.as_ref().unwrap(), colour);
                ctx4.Signal(&fence, value).unwrap();
                ctx.Flush();
            }
            finish(&copied, &format!("{b:?} round {round}"));
            let px = rb.readback2d(texture.row_pitch(), w, h, 4).unwrap();
            let want = colour.map(|c| (c * 255.0) as u8);
            assert!(px.chunks(4).all(|p| p == want), "{b:?} round {round}: {:?} want {want:?}", &px[..4]);
            // compushady signals back on the GPU; D3D11 sees it.
            main.signal_shared(&timeline, value + 1).unwrap();
            let start = Instant::now();
            while unsafe { fence.GetCompletedValue() } < value + 1 {
                assert!(start.elapsed() < Duration::from_secs(10), "{b:?}: D3D11 never saw the signal");
                std::thread::yield_now();
            }
        }
        println!("{b:?}: waited for a D3D11 fence three times");
        done += 1;
        drop((texture, timeline));
        unsafe { windows::Win32::Foundation::CloseHandle(handle) }.ok();
        clean(&device);
    }
    println!("{done} devices shared a D3D11 fence");
}

#[cfg(windows)]
fn d3d11_on(device: &Device) -> Option<(windows::Win32::Graphics::Direct3D11::ID3D11Device, windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext)> {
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
