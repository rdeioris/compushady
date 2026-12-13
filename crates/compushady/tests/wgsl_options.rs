//! `shaders::wgsl_with` and `WgslOptions`: naga's loop guard on (the default) or off, in what
//! compushady compiles, in the shader cache's key, and in what a device runs.
#![cfg(all(feature = "naga", not(target_arch = "wasm32")))]

use compushady::shaders::{self, naga_compile, WgslOptions};
use compushady::*;

/// A loop that runs to a count read from a buffer: naga cannot prove it ends, so it guards it.
const SUM: &str = r#"
@group(0) @binding(0) var<uniform> n: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    var s = 0u;
    for (var i = 0u; i < n.x; i++) {
        s += i;
    }
    out[0] = s;
}
"#;

const UNGUARDED: WgslOptions = WgslOptions { loop_bounding: false };

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

#[test]
fn the_loop_guard_follows_the_option() {
    let module = naga_compile::parse_wgsl(SUM).unwrap();
    // naga's HLSL names the guard's counter.
    let (guarded, _, _) = naga_compile::to_hlsl_with(&module, "main", WgslOptions::default()).unwrap();
    let (unguarded, _, _) = naga_compile::to_hlsl_with(&module, "main", UNGUARDED).unwrap();
    assert!(guarded.contains("loop_bound"), "the default keeps the guard:\n{guarded}");
    assert!(!unguarded.contains("loop_bound"), "loop_bounding: false drops it:\n{unguarded}");
    assert_eq!(naga_compile::to_hlsl(&module, "main").unwrap().0, guarded, "to_hlsl is the default");
    // The SPIR-V has no names: the guard is its counter's instructions.
    let (guarded, _, _) = naga_compile::to_spirv_with(&module, "main", WgslOptions::default()).unwrap();
    let (unguarded, _, _) = naga_compile::to_spirv_with(&module, "main", UNGUARDED).unwrap();
    assert!(unguarded.len() < guarded.len(), "SPIR-V without the guard is shorter ({} against {} bytes)", unguarded.len(), guarded.len());
    assert_eq!(naga_compile::to_spirv(&module, "main").unwrap().0, guarded, "to_spirv is the default");
}

#[test]
fn the_options_are_part_of_the_cache_key() {
    // The only test of this binary using the cache (one per process).
    let dir = std::env::temp_dir().join(format!("compushady-wgsl-options-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    shaders::cache::set_dir(&dir);
    let spirv = |options| shaders::wgsl_with(SUM, "main", options).blob_for(ShaderBinaryType::Spirv).unwrap().code.clone();
    let guarded = spirv(WgslOptions::default());
    // A compile of the same source without the guard is not the cached guarded one.
    let unguarded = spirv(UNGUARDED);
    assert!(unguarded.len() < guarded.len(), "the unguarded compile came from the cache: {} against {} bytes", unguarded.len(), guarded.len());
    // Each is cached under its own key.
    assert_eq!(spirv(UNGUARDED), unguarded);
    assert_eq!(spirv(WgslOptions::default()), guarded);
    shaders::cache::set_enabled(false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unguarded_loops_run_on_every_device() {
    const N: u32 = 1000;
    for device in devices() {
        for options in [WgslOptions::default(), UNGUARDED] {
            let n = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
            n.upload(&[N, 0, 0, 0].iter().flat_map(|v: &u32| v.to_le_bytes()).collect::<Vec<u8>>(), 0).unwrap();
            let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
            let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            let compute = device
                .create_compute(&shaders::wgsl_with(SUM, "main", options), ComputeDesc { cbv: &[&n], uav: &[&out], ..Default::default() })
                .unwrap_or_else(|e| panic!("{:?} {options:?}: {e}", device.backend()));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            out.copy_to(&rb, &CopyRegion::default()).unwrap();
            let got = u32::from_le_bytes(rb.readback(4, 0).unwrap()[..4].try_into().unwrap());
            assert_eq!(got, N * (N - 1) / 2, "{:?} {options:?}", device.backend());
        }
    }
}
