//! 64-bit integers and 64-bit atomics in shaders (spec 2026-12-02-int64-atomics-design §7).
mod debug_common;
use compushady::*;

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Reports of older validation layers known to be false (debug_common::old_layer_false).
    let known_false = |m: &str| debug_common::old_layer_false(m);
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Without DXC these tests cannot run: say so and return true.
fn no_dxc() -> bool {
    if shaders::dxc::available() {
        return false;
    }
    println!("skipped: no dxc");
    true
}

/// Run `shader` over `groups` thread groups with one UAV at u0 holding `init` (structured, 8-byte
/// elements, or a byte-address buffer with `stride` 0), and return the UAV's contents.
fn run(device: &Device, shader: &Shader, init: &[u64], stride: u32, groups: u32) -> Vec<u64> {
    try_run(device, shader, init, stride, groups).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()))
}

/// `run`, returning the pipeline's error instead of panicking.
fn try_run(device: &Device, shader: &Shader, init: &[u64], stride: u32, groups: u32) -> Result<Vec<u64>> {
    let size = (init.len() * 8) as u64;
    let bytes: Vec<u8> = init.iter().flat_map(|v| v.to_le_bytes()).collect();
    let up = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    let out = device.create_buffer(BufferDesc { size, stride, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    up.upload(&bytes, 0).unwrap();
    up.copy_to(&out, &CopyRegion::default()).unwrap();
    let compute = device.create_compute(shader, ComputeDesc { uav: &[&out], ..Default::default() })?;
    compute.dispatch(groups, 1, 1, &[]).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    Ok(rb.readback(0, 0).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Whether `result` is wgpu over DX12 refusing a 64-bit literal beyond 32 bits, which wgpu's HLSL
/// would truncate (the shaders below have one); says so.
fn wide_literal_refused(device: &Device, result: &Result<Vec<u64>>) -> bool {
    match result {
        Err(Error::Unsupported(m)) if device.backend() == BackendKind::Wgpu && m.contains("64-bit literal") && m.contains("wgpu over DX12") => {
            println!("skipped: {m}");
            true
        }
        _ => false,
    }
}

/// Plain 64-bit integer arithmetic, without atomics: DXIL flagged INT64_OPS runs on D3D12 devices
/// with Int64ShaderOps (and on Vulkan with shaderInt64), and is never refused as an atomic.
#[test]
fn int64_arithmetic_without_atomics() {
    if no_dxc() {
        return;
    }
    let source = "RWStructuredBuffer<uint64_t> output : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint64_t a = 0xFFFFFFFFull + id.x;
    output[id.x] = a * 3 + (a >> 31);
}
";
    let shader = shaders::hlsl(source, "main", "cs_6_0");
    let expected: Vec<u64> = (0..4u64).map(|i| (0xFFFF_FFFF + i) * 3 + ((0xFFFF_FFFF + i) >> 31)).collect();
    for device in devices() {
        if !matches!(device.backend(), BackendKind::D3D12 | BackendKind::Vulkan) {
            println!("skipped: {:?} (the test is about D3D12's Int64ShaderOps and Vulkan's shaderInt64)", device.backend());
            continue;
        }
        assert_eq!(run(&device, &shader, &[0; 4], 8, 1), expected, "{:?}", device.backend());
        clean(&device);
    }
}

/// `value_of(i)` of the shaders below: the thread index in the low word and a hash of it in the
/// high word, so values that a 32-bit atomic would order by their low words differ in the high one.
const VALUE_OF: &str = "uint64_t value_of(uint i)
{
    uint h = i * 2654435761u;
    h ^= h >> 13;
    return ((uint64_t)(h & 0xffff) << 32) | i;
}
";

fn value_of(i: u32) -> u64 {
    let mut h = i.wrapping_mul(2654435761);
    h ^= h >> 13;
    (((h & 0xffff) as u64) << 32) | i as u64
}

/// The devices with `Capabilities::int64_atomics` (`shared`: `int64_atomics_shared` too); says
/// why the others are skipped.
fn atomic_devices(shared: bool) -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            let caps = d.capabilities();
            assert!(caps.int64_atomics || !caps.int64_atomics_shared, "{:?}: int64_atomics_shared without int64_atomics", d.backend());
            let has = if shared { caps.int64_atomics_shared } else { caps.int64_atomics };
            if !has {
                println!("skipped: {:?} has no {}", d.backend(), if shared { "int64_atomics_shared" } else { "int64_atomics" });
            }
            has
        })
        .collect()
}

/// The devices with 64-bit atomic min and max on buffers (`int64_atomics` or
/// `int64_atomics_min_max`, as on Metal); says why the others are skipped.
fn min_max_devices() -> Vec<Device> {
    devices()
        .into_iter()
        .filter(|d| {
            let caps = d.capabilities();
            assert!(!caps.int64_atomics || caps.int64_atomics_min_max, "{:?}: int64_atomics without int64_atomics_min_max", d.backend());
            if !caps.int64_atomics_min_max {
                println!("skipped: {:?} has no int64_atomics_min_max", d.backend());
            }
            caps.int64_atomics_min_max
        })
        .collect()
}

/// Per slot `i % slots` of `threads` threads, `pick` (min or max) of `value_of(i)` over `init`.
fn expected(threads: u32, slots: u32, init: u64, pick: fn(u64, u64) -> u64) -> Vec<u64> {
    let mut out = vec![init; slots as usize];
    for i in 0..threads {
        let s = &mut out[(i % slots) as usize];
        *s = pick(*s, value_of(i));
    }
    out
}

/// 1,024 threads min `value_of(i)` into slot `i % 16` of a structured buffer.
#[test]
fn min_over_many_threads() {
    if no_dxc() {
        return;
    }
    let source = format!(
        "RWStructuredBuffer<uint64_t> slots : register(u0);
{VALUE_OF}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ InterlockedMin(slots[id.x % 16], value_of(id.x)); }}
"
    );
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    let want = expected(1024, 16, u64::MAX, u64::min);
    // A 32-bit atomic would order by the low words (the thread index): slot s would end at s.
    assert!(want.iter().enumerate().any(|(s, v)| *v as u32 != s as u32));
    for device in min_max_devices() {
        assert_eq!(run(&device, &shader, &[u64::MAX; 16], 8, 16), want, "{:?}", device.backend());
        clean(&device);
    }
}

/// `min_over_many_threads` with InterlockedMax, the slots starting at 0.
#[test]
fn max_over_many_threads() {
    if no_dxc() {
        return;
    }
    let source = format!(
        "RWStructuredBuffer<uint64_t> slots : register(u0);
{VALUE_OF}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ InterlockedMax(slots[id.x % 16], value_of(id.x)); }}
"
    );
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    let want = expected(1024, 16, 0, u64::max);
    for device in min_max_devices() {
        assert_eq!(run(&device, &shader, &[0; 16], 8, 16), want, "{:?}", device.backend());
        clean(&device);
    }
}

/// Signed min and max (`int64_t`): slots 0..8 min, 8..16 max of `value_of(i)` minus 2^47, so
/// half the values are negative. They need `int64_atomics` (Metal has no signed 64-bit atomics).
#[test]
fn signed_min_and_max() {
    if no_dxc() {
        return;
    }
    let source = format!(
        "RWStructuredBuffer<int64_t> slots : register(u0);
{VALUE_OF}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{{
    // 2^47, from a run-time value: wgpu over DX12 truncates folded 64-bit literals.
    int64_t v = (int64_t)value_of(id.x) - ((int64_t)(0x8000u + (id.x >> 31)) << 32);
    InterlockedMin(slots[id.x % 8], v);
    InterlockedMax(slots[8 + id.x % 8], v);
}}
"
    );
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    let mut want = vec![i64::MAX; 8];
    want.extend([i64::MIN; 8]);
    for i in 0..1024u32 {
        let v = value_of(i) as i64 - (1i64 << 47);
        let s = (i % 8) as usize;
        want[s] = want[s].min(v);
        want[8 + s] = want[8 + s].max(v);
    }
    assert!(want.iter().any(|v| *v < 0) && want.iter().any(|v| *v > 0));
    let init: Vec<u64> = want.iter().enumerate().map(|(s, _)| if s < 8 { i64::MAX as u64 } else { i64::MIN as u64 }).collect();
    for device in atomic_devices(false) {
        let got: Vec<i64> = run(&device, &shader, &init, 8, 16).into_iter().map(|v| v as i64).collect();
        assert_eq!(got, want, "{:?}", device.backend());
        clean(&device);
    }
}

/// Where only min and max are there (`int64_atomics_min_max` without `int64_atomics`, as on
/// Metal), a min that reads the original value, a signed max and an add are refused with
/// `Unsupported`.
#[test]
fn min_max_only_refuses_the_rest() {
    if no_dxc() {
        return;
    }
    let returning = shaders::hlsl(
        "RWStructuredBuffer<uint64_t> slots : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { uint64_t was; InterlockedMin(slots[0], (uint64_t)id.x, was); slots[1 + id.x] = was; }
",
        "main",
        "cs_6_6",
    );
    let signed = shaders::hlsl(
        "RWStructuredBuffer<int64_t> slots : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedMax(slots[0], (int64_t)id.x - 32); }
",
        "main",
        "cs_6_6",
    );
    let add = shaders::hlsl(
        "RWStructuredBuffer<uint64_t> slots : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { InterlockedAdd(slots[0], (uint64_t)id.x); }
",
        "main",
        "cs_6_6",
    );
    for device in devices() {
        let caps = device.capabilities();
        if caps.int64_atomics || !caps.int64_atomics_min_max {
            continue;
        }
        for (shader, what) in [(&returning, "returning min"), (&signed, "signed max"), (&add, "add")] {
            let result = try_run(&device, shader, &[0; 65], 8, 1);
            assert!(matches!(result, Err(Error::Unsupported(_))), "{:?}: {what}: {:?}", device.backend(), result.err());
        }
        clean(&device);
    }
}

/// 4,096 threads each add 2^32 / 4096 + 1: the sum carries into the high word.
#[test]
fn add_carries_into_the_high_word() {
    if no_dxc() {
        return;
    }
    let source = "RWStructuredBuffer<uint64_t> slots : register(u0);
[numthreads(64, 1, 1)]
void main() { InterlockedAdd(slots[0], 0x100000000ull / 4096 + 1); }
";
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    for device in atomic_devices(false) {
        assert_eq!(run(&device, &shader, &[0], 8, 64), [0x1_0000_1000], "{:?}", device.backend());
        clean(&device);
    }
}

/// 1,024 threads each add 1 with a compare-exchange loop, from 0xFFFF_FF00 across 2^32.
#[test]
fn compare_exchange_crosses_2_32() {
    if no_dxc() {
        return;
    }
    // The loop is bounded: a broken atomic gives a wrong sum, not a hang.
    let source = "RWStructuredBuffer<uint64_t> slots : register(u0);
[numthreads(64, 1, 1)]
void main()
{
    uint64_t expected = 0xFFFFFF00ull;
    for (uint n = 0; n < 4096; n++)
    {
        uint64_t original;
        InterlockedCompareExchange(slots[0], expected, expected + 1, original);
        if (original == expected)
            break;
        expected = original;
    }
}
";
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    for device in atomic_devices(false) {
        assert_eq!(run(&device, &shader, &[0xFFFF_FF00], 8, 16), [0x1_0000_0300], "{:?}", device.backend());
        clean(&device);
    }
}

/// InterlockedMin64 at 8-byte offsets of a byte-address buffer, checked as `min_over_many_threads`.
/// D3D12 only: DXC compiles it to SPIR-V as a 32-bit atomic (spec §4.4), which could pass by
/// accident elsewhere.
#[test]
fn byte_address_min() {
    if no_dxc() {
        return;
    }
    let source = format!(
        "RWByteAddressBuffer slots : register(u0);
{VALUE_OF}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ slots.InterlockedMin64((id.x % 16) * 8, value_of(id.x)); }}
"
    );
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    let want = expected(1024, 16, u64::MAX, u64::min);
    for device in atomic_devices(false) {
        if device.backend() != BackendKind::D3D12 {
            println!("skipped: {:?} (byte-address 64-bit atomics are D3D12 only)", device.backend());
            continue;
        }
        assert_eq!(run(&device, &shader, &[u64::MAX; 16], 0, 16), want, "{:?}", device.backend());
        clean(&device);
    }
}

/// 64 groups of 64 threads min `value_of(i)` into a group-shared `uint64_t[4]` (slot `i % 4`);
/// thread 0 of every group writes its group's array out.
#[test]
fn groupshared_min() {
    if no_dxc() {
        return;
    }
    let source = format!(
        "RWStructuredBuffer<uint64_t> slots : register(u0);
groupshared uint64_t shared_min[4];
{VALUE_OF}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{{
    if (index < 4)
        shared_min[index] = 0xFFFFFFFFFFFFFFFFull;
    GroupMemoryBarrierWithGroupSync();
    InterlockedMin(shared_min[index % 4], value_of(id.x));
    GroupMemoryBarrierWithGroupSync();
    if (index == 0)
    {{
        for (uint k = 0; k < 4; k++)
            slots[group.x * 4 + k] = shared_min[k];
    }}
}}
"
    );
    let shader = shaders::hlsl(source, "main", "cs_6_6");
    let mut want = vec![u64::MAX; 256];
    for i in 0..4096u32 {
        let s = &mut want[((i / 64) * 4 + i % 4) as usize];
        *s = (*s).min(value_of(i));
    }
    for device in atomic_devices(true) {
        // 0xFFFFFFFFFFFFFFFF is refused on wgpu over DX12.
        let result = try_run(&device, &shader, &[0; 256], 8, 64);
        if wide_literal_refused(&device, &result) {
            continue;
        }
        assert_eq!(result.unwrap_or_else(|e| panic!("{:?}: {e}", device.backend())), want, "{:?}", device.backend());
        clean(&device);
    }
}

/// WGSL `atomicMin` and `atomicAdd` on `array<atomic<u64>>`: threads below 1,024 min
/// `value_of(i)` into slot `i % 16`, as `min_over_many_threads`, and all 4,096 add
/// 2^32 / 4096 + 1 into slot 16, as `add_carries_into_the_high_word`.
#[test]
fn wgsl_min_and_add() {
    let shader = shaders::wgsl(
        "@group(0) @binding(0) var<storage, read_write> slots: array<atomic<u64>>;
fn value_of(i: u32) -> u64 {
    var h = i * 2654435761u;
    h ^= h >> 13u;
    return (u64(h & 0xffffu) << 32u) | u64(i);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 1024u) {
        atomicMin(&slots[id.x % 16u], value_of(id.x));
    }
    atomicAdd(&slots[16], 0x100000000lu / 4096lu + 1lu);
}
",
        "main",
    );
    let mut want = expected(1024, 16, u64::MAX, u64::min);
    want.push(0x1_0000_1000);
    let mut init = vec![u64::MAX; 16];
    init.push(0);
    for device in atomic_devices(false) {
        // WGSL reaches D3D12 as HLSL compiled by DXC.
        if device.backend() == BackendKind::D3D12 && no_dxc() {
            continue;
        }
        // naga leaves 0x100000000lu / 4096lu to run time: on D3D12 this checks that its HLSL keeps
        // the literal 64-bit; wgpu over DX12 refuses it.
        let result = try_run(&device, &shader, &init, 8, 64);
        if wide_literal_refused(&device, &result) {
            continue;
        }
        assert_eq!(result.unwrap_or_else(|e| panic!("{:?}: {e}", device.backend())), want, "{:?}", device.backend());
        clean(&device);
    }
}
