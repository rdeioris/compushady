//! What a WGSL function read from a private or workgroup variable stays what it was when it
//! calls a function that writes the variable. (SPIRV-Cross put such reads after the call in MSL.)
#![cfg(all(feature = "naga", not(target_arch = "wasm32")))]

use compushady::*;

const WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
var<private> top: u32;
var<private> pair: array<u32, 2>;
var<workgroup> shared_top: u32;

fn push(v: u32) {
    top += v;
    pair[v & 1u] += v;
    shared_top += v;
}
fn doubled() -> u32 { return top * 2u; }
fn doubled_deep() -> u32 { return doubled() + 1u; }

fn read_private() -> u32 { let was = top; push(3u); return was; }
fn read_element(i: u32) -> u32 { let was = pair[i]; push(3u); return was; }
fn read_workgroup() -> u32 { let was = shared_top; push(3u); return was; }
fn read_pointer(p: ptr<private, u32>) -> u32 { let was = *p; *p = 100u; bump(p); return was; }
fn bump(p: ptr<private, u32>) { *p += 1u; }
fn read_in_call() -> u32 { let was = doubled(); push(3u); return was; }
fn read_array() -> u32 { let was = pair; push(3u); return was[1]; }
fn read_in_loop() -> u32 {
    var sum = 0u;
    for (var i = 0u; i < 3u; i++) {
        let was = top;
        if (i & 1u) == 0u { push(1u); }
        sum = sum * 1000u + was;
    }
    return sum;
}
fn read_in_deep_call() -> u32 { let was = doubled_deep(); push(3u); return was; }

@compute @workgroup_size(1)
fn main() {
    out[0] = read_private();
    out[1] = read_element(1u);
    out[2] = read_workgroup();
    out[3] = read_in_call();
    out[4] = read_in_deep_call();
    out[5] = read_pointer(&top);
    let was = top;
    push(1u);
    out[6] = was;
    let twice = doubled();
    push(1u);
    out[7] = twice;
    out[8] = read_array();
    out[9] = read_in_loop();
}
"#;

#[test]
fn a_read_stays_before_the_call_that_writes() {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    for backend in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)) {
        let Ok(device) = Device::best(backend) else { continue };
        let uav = device.create_buffer(BufferDesc { size: 40, stride: 4, ..Default::default() }).unwrap();
        let back = device.create_buffer(BufferDesc { size: 40, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let compute = device.create_compute(&shaders::wgsl(WGSL, "main"), ComputeDesc { uav: &[&uav], ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        uav.copy_to(&back, &CopyRegion::default()).unwrap();
        let got: Vec<u32> = back.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, [0, 3, 6, 18, 25, 15, 101, 204, 17, 106107107], "{backend:?}");
    }
}

/// The same without a Metal device: in the MSL, a function that calls `push(3)` returns what it
/// stored in a local before the call. (The SPIR-V has no names: the call is known by its `3u`.)
#[test]
#[cfg(feature = "spirv-cross")]
fn the_msl_reads_before_the_call() {
    let blob = shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Msl).unwrap();
    let msl = String::from_utf8(blob.code).unwrap();
    let mut checked = 0;
    for body in msl.split("\n}\n") {
        let Some(push) = body.find("(3u, ") else { continue };
        let Some(returned) = body.find("return ") else { continue };
        let name: String = body[returned + 7..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        let set = body.find(&format!(" {name} = ")).unwrap_or_else(|| panic!("returns no local:{body}"));
        assert!(set < push && push < returned, "reads after the call:{body}");
        checked += 1;
    }
    assert_eq!(checked, 6, "{msl}");
}
