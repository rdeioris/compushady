//! Driver pipeline caches (`BackendOptions::pipeline_cache`): a `VkPipelineCache` on Vulkan and
//! an `ID3D12PipelineLibrary` on D3D12, kept in `pipelines/` of the shader cache's directory.
#![cfg(all(feature = "dxc", not(target_arch = "wasm32")))]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use compushady::shaders::{self, CompileOptions, cache};
use compushady::*;

/// The cache directory is one per process: the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

struct Fresh {
    dir: PathBuf,
    _turn: MutexGuard<'static, ()>,
}

impl Fresh {
    fn new(name: &str) -> Self {
        let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("compushady-pipeline-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        cache::set_dir(&dir);
        Self { dir, _turn: turn }
    }

    /// The pipeline cache files of `backend`.
    fn files(&self, backend: BackendKind) -> Vec<PathBuf> {
        let prefix = format!("{}-", backend.name());
        let mut found: Vec<PathBuf> = std::fs::read_dir(self.dir.join("pipelines"))
            .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&prefix))).collect())
            .unwrap_or_default();
        found.sort();
        found
    }
}

impl Drop for Fresh {
    fn drop(&mut self) {
        cache::set_enabled(false);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The backends with a driver pipeline cache, restricted by COMPUSHADY_TEST_BACKEND.
fn backends() -> Vec<BackendKind> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| matches!(b, BackendKind::Vulkan | BackendKind::D3D12)).filter(|b| only.is_none_or(|o| o == *b)).collect()
}

fn device(backend: BackendKind, pipeline_cache: bool) -> Option<Device> {
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    Device::pick_best(Device::discover_with(backend, BackendOptions { pipeline_cache, debug, ..Default::default() }).ok()?).ok()
}

const COMPUTE: &str = "RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { uint v = VALUE; for (uint i = 0; i < 4; i++) v = v * 3 + i; output[0] = v; }
";

fn expected(value: u32) -> u32 {
    (0..4).fold(value, |v, i| v * 3 + i)
}

/// Compile and run `COMPUTE` with `VALUE=value`.
fn compute(device: &Device, value: u32) -> u32 {
    let shader = shaders::hlsl_with(COMPUTE, "main", "cs_6_0", CompileOptions::default().define("VALUE", value.to_string()));
    let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let pipeline = device.create_compute(&shader, ComputeDesc { uav: &[&out], ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
    pipeline.dispatch(1, 1, 1, &[]).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    u32::from_le_bytes(rb.readback(0, 0).unwrap()[..4].try_into().unwrap())
}

const TRIANGLE: &str = "float4 vs(uint id : SV_VertexID) : SV_Position { float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) }; return float4(p[id], 0.5, 1); }
float4 ps() : SV_Target { return float4(0, 1, 0, 1); }
";

/// Draw a full-screen triangle and return the centre pixel; `None` without a rasterizer.
fn draw(device: &Device, blend: bool) -> Option<Vec<u8>> {
    let color = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
    let vs = shaders::hlsl(TRIANGLE, "vs", "vs_6_0");
    let ps = shaders::hlsl(TRIANGLE, "ps", "ps_6_0");
    let additive = BlendState { color: BlendComponent { src: BlendFactor::One, dst: BlendFactor::One, op: BlendOp::Add }, ..Default::default() };
    let blends = [if blend { additive } else { BlendState::default() }];
    let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&color], blend: &blends, ..Default::default() }) {
        Err(Error::Unsupported(_)) => return None,
        other => other.unwrap_or_else(|e| panic!("{:?}: {e}", device.backend())),
    };
    r.clear([0.0, 0.0, 1.0, 1.0]).unwrap();
    r.draw(3, 1, 0, 0, &[]).unwrap();
    let rb = device.create_buffer(BufferDesc { size: color.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    color.copy_to(&rb, &CopyRegion::default()).unwrap();
    let all = rb.readback2d(color.row_pitch(), 16, 16, 4).unwrap();
    Some(all[(8 * 16 + 8) * 4..][..4].to_vec())
}

fn assert_draws(device: &Device) {
    if let Some(pixel) = draw(device, false) {
        assert_eq!(pixel, [0, 255, 0, 255], "{:?}", device.backend());
        // The same shaders with another blend state are another pipeline.
        assert_eq!(draw(device, true).unwrap(), [0, 255, 255, 255], "{:?} additive", device.backend());
    }
}

#[test]
fn saved_when_the_device_is_dropped_and_loaded_by_the_next() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for backend in backends() {
        let fresh = Fresh::new("saved");
        let Some(first) = device(backend, true) else { continue };
        assert_eq!(compute(&first, 5), expected(5), "{backend:?}");
        assert_draws(&first);
        let messages = first.debug_messages();
        assert!(messages.iter().all(|m| !m.to_lowercase().contains("pipeline")), "{backend:?}: {messages:?}");
        // Nothing is written while the device lives.
        assert!(fresh.files(backend).is_empty(), "{backend:?}");
        drop(first);
        let files = fresh.files(backend);
        assert_eq!(files.len(), 1, "{backend:?}: one file per adapter and driver");
        let saved = std::fs::read(&files[0]).unwrap();
        assert!(saved.len() > 64, "{backend:?}: {} bytes", saved.len());

        // The next device starts from the file: the same pipelines add nothing to it.
        let second = device(backend, true).unwrap();
        assert_eq!(compute(&second, 5), expected(5), "{backend:?} from the cache");
        assert_draws(&second);
        drop(second);
        assert_eq!(fresh.files(backend), files, "{backend:?}");
        assert_eq!(std::fs::read(&files[0]).unwrap(), saved, "{backend:?}: every pipeline was in the file");

        // A new pipeline is added to what was loaded.
        let third = device(backend, true).unwrap();
        assert_eq!(compute(&third, 5), expected(5), "{backend:?}");
        assert_eq!(compute(&third, 6), expected(6), "{backend:?}");
        drop(third);
        let grown = std::fs::read(&files[0]).unwrap();
        assert!(grown.len() > saved.len(), "{backend:?}: {} then {} bytes", saved.len(), grown.len());

        // And all of them are there for the one after.
        let fourth = device(backend, true).unwrap();
        for value in [5, 6] {
            assert_eq!(compute(&fourth, value), expected(value), "{backend:?}");
        }
        assert_draws(&fourth);
        drop(fourth);
        assert_eq!(std::fs::read(&files[0]).unwrap(), grown, "{backend:?}");
    }
}

#[test]
fn saved_on_demand_while_the_device_lives() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for backend in backends() {
        let fresh = Fresh::new("on-demand");
        let Some(first) = device(backend, true) else { continue };
        assert_eq!(compute(&first, 11), expected(11), "{backend:?}");
        assert!(first.save_pipeline_cache(), "{backend:?}: a new pipeline is written");
        let files = fresh.files(backend);
        assert_eq!(files.len(), 1, "{backend:?}");
        let saved = std::fs::read(&files[0]).unwrap();
        assert!(!first.save_pipeline_cache(), "{backend:?}: nothing new since");
        assert_eq!(compute(&first, 12), expected(12), "{backend:?}");
        assert!(first.save_pipeline_cache(), "{backend:?}: another pipeline");
        let grown = std::fs::read(&files[0]).unwrap();
        assert!(grown.len() > saved.len(), "{backend:?}: {} then {} bytes", saved.len(), grown.len());
        // A device that is never dropped (a killed process): what it saved is what the next one
        // reads. (On D3D12 a second device on the adapter is the same one while it lives.)
        drop(first);
        let second = device(backend, true).unwrap();
        assert_eq!(compute(&second, 11), expected(11), "{backend:?}");
        assert_eq!(compute(&second, 12), expected(12), "{backend:?}");
        assert!(!second.save_pipeline_cache(), "{backend:?}: both were in the file");
        drop(second);
        // Off: nothing to write.
        let off = device(backend, false).unwrap();
        assert_eq!(compute(&off, 13), expected(13), "{backend:?}");
        assert!(!off.save_pipeline_cache(), "{backend:?}");
    }
}

#[test]
fn a_file_the_driver_refuses_is_replaced() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for backend in backends() {
        let fresh = Fresh::new("refused");
        let Some(first) = device(backend, true) else { continue };
        assert_eq!(compute(&first, 7), expected(7));
        drop(first);
        let file = fresh.files(backend).pop().unwrap();
        let good = std::fs::read(&file).unwrap();
        // What the driver wrote, inside compushady's container (magic, checksum).
        let payload = &good[24..];
        let flipped = |at: usize| {
            let mut data = payload.to_vec();
            data[at] ^= 0x55;
            data
        };
        // Files damaged on disk (the container says so), and whole files holding what the
        // driver cannot take: garbage, its own data cut short, and its header changed.
        let raw: Vec<(&str, Vec<u8>)> = vec![("truncated", good[..good.len() / 2].to_vec()), ("empty", Vec::new()), ("not a cache", b"not a pipeline cache".to_vec())];
        let wrapped: Vec<(&str, Vec<u8>)> = vec![
            ("garbage", vec![0xAB; 4096]),
            ("cut short", payload[..payload.len() / 2].to_vec()),
            ("only a few bytes", payload[..8].to_vec()),
            ("another header", flipped(9)),
            ("another device", flipped(20)),
        ];
        for (name, data, wrap) in raw.into_iter().map(|(n, d)| (n, d, false)).chain(wrapped.into_iter().map(|(n, d)| (n, d, true))) {
            if wrap {
                assert!(cache::write_pipeline_file(&file, &data));
            } else {
                std::fs::write(&file, &data).unwrap();
            }
            let device = device(backend, true).unwrap_or_else(|| panic!("{backend:?} {name}: no device"));
            assert_eq!(compute(&device, 7), expected(7), "{backend:?} {name}");
            // No complaint about a file damaged on disk: the driver never sees it. A whole file
            // holding the driver's own data cut short cannot come from compushady (the checksum
            // covers it); a Vulkan driver handed one may say that it left an entry out.
            let messages = device.debug_messages();
            assert!(wrap && backend == BackendKind::Vulkan || messages.iter().all(|m| !m.to_lowercase().contains("pipeline")), "{backend:?} {name}: {messages:?}");
            drop(device);
            // Replaced by a file the next device takes.
            let replaced = std::fs::read(&file).unwrap();
            assert!(replaced.len() > 64 && replaced != data, "{backend:?} {name}");
            let device = self::device(backend, true).unwrap();
            assert_eq!(compute(&device, 7), expected(7), "{backend:?} after {name}");
            drop(device);
            assert_eq!(std::fs::read(&file).unwrap(), replaced, "{backend:?} after {name}");
        }
    }
}

#[test]
fn off_unless_asked_for() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for backend in backends() {
        let fresh = Fresh::new("off");
        // Without the option.
        let Some(plain) = device(backend, false) else { continue };
        assert_eq!(compute(&plain, 9), expected(9));
        drop(plain);
        assert!(fresh.files(backend).is_empty(), "{backend:?}");
        assert!(!has_pipelines(&fresh.dir));
        // With the option and the shader cache off: there is no directory to keep it in.
        cache::set_enabled(false);
        let no_cache = device(backend, true).unwrap();
        assert_eq!(compute(&no_cache, 9), expected(9));
        drop(no_cache);
        cache::set_enabled(true);
        assert!(!has_pipelines(&fresh.dir));
        // clear() deletes the pipeline caches with the shader entries.
        let cached = device(backend, true).unwrap();
        assert_eq!(compute(&cached, 9), expected(9));
        drop(cached);
        assert_eq!(fresh.files(backend).len(), 1);
        cache::clear().unwrap();
        assert!(fresh.files(backend).is_empty());
    }
}

fn has_pipelines(dir: &Path) -> bool {
    dir.join("pipelines").exists()
}
