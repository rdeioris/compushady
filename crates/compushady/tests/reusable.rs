//! Reusable command lists (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md
//! §8, tests 1 to 9 and 12), and the replay of a render pass and what `finish` gives back (§5.1,
//! §5.4). Every test skips devices without `Capabilities::reusable_lists`.
//!
//! With `COMPUSHADY_TEST_DEBUG=1` devices are created with validation, and every test fails on
//! a validation report (run with `--test-threads=1` to attribute one to its test).
mod debug_common;

use compushady::*;
use debug_common::*;

/// Devices with reusable lists, when DXC can compile the tests' shaders; says why others are
/// skipped.
fn reusable_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            if !d.capabilities().reusable_lists {
                assert!(matches!(d.create_reusable_command_list(), Err(Error::Unsupported(_))), "{:?}", d.backend());
                println!("skipped: {:?} has no reusable command lists", d.backend());
            }
            d.capabilities().reusable_lists
        })
        .collect()
}

fn u32s(device: &Device, buffer: &Buffer) -> Vec<u32> {
    words_of(device, buffer).into_iter().map(u32::from_le_bytes).collect()
}

/// `data[0] += 1`.
const COUNT: &str = r#"
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { data[0] += 1; }
"#;

/// `data[0] += 1` once per group.
const COUNT_GROUPS: &str = r#"
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { InterlockedAdd(data[0], 1); }
"#;

/// `dst[i] = src[i] * 2` for 64 elements.
const DOUBLE: &str = r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2; }
"#;

/// The texel at (0, 0) of `t` takes `src[0]`.
const WRITE_TEXEL: &str = r#"
StructuredBuffer<float> src : register(t0);
RWTexture2D<float> t : register(u0);
[numthreads(1, 1, 1)]
void main() { t[uint2(0, 0)] = src[0]; }
"#;

/// A counter buffer (one u32, 0) and the pipeline adding 1 to it.
fn counter(device: &Device) -> (Compute, Buffer) {
    let data = gpu_buffer(device, &bytes(&[0u32]), 4);
    let c = device.create_compute(&shaders::hlsl(COUNT, "main", "cs_6_0"), ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
    (c, data)
}

#[test]
fn counter_runs_once_per_submit() {
    for device in reusable_devices() {
        let (c, data) = counter(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let fences: Vec<Fence> = (0..5).map(|_| device.submit_recorded(&recorded).unwrap()).collect();
        fences.last().unwrap().wait().unwrap();
        assert_eq!(u32s(&device, &data), [5], "{:?}", device.backend());
        clean(&device);
    }
}

#[test]
fn upload_between_submits() {
    for device in reusable_devices() {
        let upload = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let src = gpu_buffer(&device, &bytes(&[0u32; 64]), 4);
        let dst = gpu_buffer(&device, &bytes(&[0u32; 64]), 4);
        let double = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { srv: &[&src], uav: &[&dst], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&upload, &src, &CopyRegion::default()).unwrap();
        list.dispatch(&double, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for k in 1..=3u32 {
            let values: Vec<u32> = (0..64).map(|i| k * 100 + i).collect();
            upload.upload(&bytes(&values), 0).unwrap();
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            let expected: Vec<u32> = values.iter().map(|v| v * 2).collect();
            assert_eq!(u32s(&device, &dst), expected, "{:?}: submit {k}", device.backend());
        }
        clean(&device);
    }
}

#[test]
fn indirect_arguments_are_read_at_execution() {
    for device in reusable_devices() {
        let upload = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let args = device.create_buffer(BufferDesc { size: 12, ..Default::default() }).unwrap();
        let data = gpu_buffer(&device, &bytes(&[0u32]), 4);
        let c = device.create_compute(&shaders::hlsl(COUNT_GROUPS, "main", "cs_6_0"), ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&upload, &args, &CopyRegion::default()).unwrap();
        list.dispatch_indirect(&c, &args, 0, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let mut total = 0;
        for groups in [2u32, 5, 3] {
            upload.upload(&bytes(&[groups, 1, 1]), 0).unwrap();
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            total += groups;
            assert_eq!(u32s(&device, &data), [total], "{:?}: {groups} groups", device.backend());
        }
        clean(&device);
    }
}

#[test]
fn rebinding_does_not_reach_a_finished_list() {
    for device in reusable_devices() {
        let (c, a) = counter(&device);
        let b = gpu_buffer(&device, &bytes(&[0u32]), 4);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        c.bind_uav(0, &b).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        assert_eq!((u32s(&device, &a), u32s(&device, &b)), (vec![1], vec![0]), "{:?}", device.backend());
        // The rebind took: a new list writes B.
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!((u32s(&device, &a), u32s(&device, &b)), (vec![1], vec![1]), "{:?}", device.backend());
        clean(&device);
    }
}

#[test]
fn fixups_between_reusable_and_one_shot_lists() {
    for device in reusable_devices() {
        let texture = device.create_texture(TextureDesc::d2(1, 1, Format::R32_FLOAT)).unwrap();
        let upload = device.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let src = gpu_buffer(&device, &bytes(&[0f32]), 4);
        let write = device.create_compute(&shaders::hlsl(WRITE_TEXEL, "main", "cs_6_0"), ComputeDesc { srv: &[&src], uav: &[&texture], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&upload, &src, &CopyRegion::default()).unwrap();
        list.dispatch(&write, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let rb = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for k in 1..=3 {
            upload.upload(&(k as f32).to_le_bytes(), 0).unwrap();
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            // A one-shot list reads the texture between the recorded list's writes.
            texture.copy_to(&rb, &CopyRegion::default()).unwrap();
            assert_eq!(f32::from_le_bytes(rb.readback(4, 0).unwrap().try_into().unwrap()), k as f32, "{:?}: submit {k}", device.backend());
        }
        clean(&device);
    }
}

/// A long loop of about `iterations / 2^20 * 2` ms on a desktop GPU over a zeroed buffer.
fn long_on_zeros(device: &Device, iterations: u32) -> (Compute, Buffer) {
    let shader = shaders::hlsl_with(LONG, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("ITER".into(), iterations.to_string())], ..Default::default() });
    let data = gpu_buffer(device, &bytes(&[0u32; 64 * 64]), 4);
    let c = device.create_compute(&shader, ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
    (c, data)
}

#[test]
fn drop_while_in_flight() {
    let _busy = busy_gpu();
    for device in reusable_devices() {
        // About 50 ms on a desktop GPU.
        let (c, data) = long_on_zeros(&device, LONG_50_MS);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let fence = device.submit_recorded(&recorded).unwrap();
        drop(recorded);
        drop(c);
        fence.wait().unwrap();
        // The same work as a one-shot list.
        let (c2, expected) = long_on_zeros(&device, LONG_50_MS);
        c2.dispatch(64, 1, 1, &[]).unwrap();
        let got = u32s(&device, &data);
        assert!(got.iter().any(|v| *v != 0), "{:?}: nothing ran", device.backend());
        assert_eq!(got, u32s(&device, &expected), "{:?}", device.backend());
        clean(&device);
    }
}

#[test]
fn timestamps_in_a_recorded_list() {
    for device in reusable_devices() {
        if !device.capabilities().timestamps {
            println!("skipped: {:?} has no timestamps", device.backend());
            continue;
        }
        let (c, _data) = long_on_zeros(&device, 1 << 16);
        let q = device.create_timestamps(2).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.write_timestamp(&q, 0).unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        list.write_timestamp(&q, 1).unwrap();
        list.resolve_timestamps(&q, 0..2, &rb, 0).unwrap();
        let recorded = list.finish().unwrap();
        let mut previous: Option<Vec<u64>> = None;
        for k in 1..=3 {
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            let t: Vec<u64> = rb.readback(0, 0).unwrap().chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            assert!(t[0] > 0 && t[1] >= t[0], "{:?}: submit {k}: {t:?}", device.backend());
            if let Some(p) = &previous {
                assert_ne!(&t, p, "{:?}: submit {k} resolved the previous ticks", device.backend());
            }
            previous = Some(t);
        }
        clean(&device);
    }
}

#[test]
fn labels_and_groups() {
    for device in reusable_devices() {
        let (c, data) = counter(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_label("tick");
        list.push_group("frame");
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.marker("counted");
        list.pop_group().unwrap();
        let recorded = list.finish().unwrap();
        assert_eq!(recorded.label(), "tick");
        recorded.set_label("tick 2");
        assert_eq!(recorded.label(), "tick 2");
        device.submit_recorded(&recorded).unwrap();
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        assert_eq!(u32s(&device, &data), [2], "{:?}", device.backend());
        clean(&device);
    }
}

/// `out_[0] += 1` through the descriptor heap (UAV 0 of a pipeline with 4 bindless slots).
const BINDLESS_COUNT: &str = r#"
static const uint SLOTS = 4;
[numthreads(1, 1, 1)]
void main()
{
    RWStructuredBuffer<uint> out_ = ResourceDescriptorHeap[2 * SLOTS + 0];
    out_[0] += 1;
}
"#;

#[test]
fn bindless_recorded_list() {
    for device in reusable_devices() {
        if !device.capabilities().bindless {
            println!("skipped: {:?} has no bindless pipelines", device.backend());
            continue;
        }
        let (c, a) = counter(&device);
        let b = gpu_buffer(&device, &bytes(&[0u32]), 4);
        let created = device.create_compute(&shaders::hlsl(BINDLESS_COUNT, "main", "cs_6_6"), ComputeDesc { uav: &[&b], bindless: 4, ..Default::default() });
        let bindless = match created {
            Err(Error::Unsupported(m)) => {
                println!("skipped: {:?}: {m}", device.backend());
                continue;
            }
            other => other.unwrap(),
        };
        // Plain, bindless, plain: the bindless dispatch is fenced on both sides.
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.dispatch(&bindless, 1, 1, 1, &[]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for k in 1..=3u32 {
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            assert_eq!((u32s(&device, &a), u32s(&device, &b)), (vec![2 * k], vec![k]), "{:?}: submit {k}", device.backend());
        }
        clean(&device);
    }
}

#[test]
fn finish_errors() {
    for device in reusable_devices() {
        let value = |r: Result<RecordedList>| matches!(r, Err(Error::Value(_)));
        assert!(value(device.create_command_list().unwrap().finish()), "{:?}: a plain list", device.backend());
        let mut open = device.create_reusable_command_list().unwrap();
        open.push_group("frame");
        assert!(value(open.finish()), "{:?}: an open group", device.backend());
        if device.capabilities().rasterizer {
            let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
            let mut pass = device.create_reusable_command_list().unwrap();
            pass.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
            assert!(value(pass.finish()), "{:?}: an open render pass", device.backend());
        }
        let recorded = device.create_reusable_command_list().unwrap().finish().unwrap();
        clean(&device);
        device.debug_lose("test hook");
        assert!(matches!(device.submit_recorded(&recorded), Err(Error::DeviceLost { .. })), "{:?}", device.backend());
    }
}

#[test]
fn submit_once() {
    for device in reusable_devices() {
        let (c, data) = counter(&device);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(u32s(&device, &data), [1], "{:?}", device.backend());
        clean(&device);
    }
}

/// A full-screen triangle in the colour `color[0]`.
const FILL: &str = r#"
StructuredBuffer<float4> color : register(t0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0.5, 1);
}
float4 ps() : SV_Target { return color[0]; }
"#;

/// u0[0] = texel (4, 4) of t0.
const FETCH: &str = r#"
Texture2D<float4> source : register(t0);
RWStructuredBuffer<float4> result : register(u0);
[numthreads(1, 1, 1)]
void main() { result[0] = source.Load(int3(4, 4, 0)); }
"#;

#[test]
fn render_pass_in_a_recorded_list() {
    for device in reusable_devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no rasterizer", device.backend());
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
        let upload = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let color = gpu_buffer(&device, &bytes(&[0f32; 4]), 16);
        let out = gpu_buffer(&device, &bytes(&[0f32; 4]), 16);
        let r = device
            .create_rasterizer(&shaders::hlsl(FILL, "vs", "vs_6_0"), &shaders::hlsl(FILL, "ps", "ps_6_0"), RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], srv: &[&color], ..Default::default() })
            .unwrap();
        let fetch = device.create_compute(&shaders::hlsl(FETCH, "main", "cs_6_0"), ComputeDesc { srv: &[&target], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&upload, &color, &CopyRegion::default()).unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        list.set_viewport(Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }).unwrap();
        list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        list.end_render().unwrap();
        list.dispatch(&fetch, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for (k, rgba) in [[1f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]].into_iter().enumerate() {
            upload.upload(&bytes(&rgba), 0).unwrap();
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
            let got: Vec<f32> = u32s(&device, &out).into_iter().map(f32::from_bits).collect();
            assert_eq!(got, rgba, "{:?}: submit {}", device.backend(), k + 1);
        }
        clean(&device);
    }
}

#[test]
fn finish_gives_back_what_the_recording_took() {
    for device in reusable_devices() {
        if !device.capabilities().timestamps {
            println!("skipped: {:?} has no timestamps", device.backend());
            continue;
        }
        let q = device.create_timestamps(2).unwrap();
        // More lists than Metal's sample pool has chunks (256): a recording whose samples
        // `finish` kept would exhaust it.
        let mut kept = Vec::new();
        for i in 0..300 {
            let mut list = device.create_reusable_command_list().unwrap();
            list.write_timestamp(&q, 0).unwrap_or_else(|e| panic!("{:?}: list {i}: {e}", device.backend()));
            kept.push(list.finish().unwrap());
        }
        let mut list = device.create_command_list().unwrap();
        list.write_timestamp(&q, 1).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        // The recorded lists still submit (each takes its samples at the submission).
        device.submit_recorded(&kept[0]).unwrap().wait().unwrap();
        clean(&device);
    }
}

/// The native copies of a recorded list that submissions take turns with: two on D3D12. On
/// Vulkan the one recorded command buffer (SIMULTANEOUS_USE) executes again however many
/// submissions of it run. None on Metal, which always replays the log.
fn native_copies(device: &Device) -> u64 {
    match device.backend() {
        BackendKind::D3D12 => 2,
        BackendKind::Vulkan => u64::MAX,
        _ => 0,
    }
}

/// Spec §4.3: a renderer with two frames in flight, each waiting only for the submission
/// two before it. D3D12 always finds a native copy that has finished (no debug-layer error 553
/// with `COMPUSHADY_TEST_DEBUG=1`), and every submission counts once.
#[test]
fn two_frames_in_flight() {
    let _busy = busy_gpu();
    for device in reusable_devices() {
        let (c, data) = counter(&device);
        let (busy, _busy_data) = long_on_zeros(&device, 1 << 20);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&busy, 64, 1, 1, &[]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let mut fences: Vec<Fence> = Vec::new();
        for i in 0..6 {
            if i >= 2 {
                fences[i - 2].wait().unwrap();
            }
            fences.push(device.submit_recorded(&recorded).unwrap());
        }
        fences.last().unwrap().wait().unwrap();
        assert_eq!(u32s(&device, &data), [6], "{:?}", device.backend());
        let replays = if native_copies(&device) >= 2 { 0 } else { 6 };
        assert_eq!(recorded.debug_replays(), replays, "{:?}", device.backend());
        assert_eq!(recorded.debug_submit_count(), 6 - replays, "{:?}", device.backend());
        clean(&device);
    }
}

/// Spec §4.3: three submissions in flight at once, each about 50 ms long, so that none
/// completes before the third is submitted. On D3D12 the third finds both native copies
/// running and replays the log; Vulkan never replays. The results are those of three runs
/// everywhere.
#[test]
fn three_deep_replays() {
    let _busy = busy_gpu();
    for device in reusable_devices() {
        let (c, data) = long_on_zeros(&device, LONG_50_MS);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let fences: Vec<Fence> = (0..3).map(|_| device.submit_recorded(&recorded).unwrap()).collect();
        // Asked after the third submission: if the first still runs, it ran during all of them.
        let overlapped = !fences[0].is_done();
        fences.last().unwrap().wait().unwrap();
        // With every native copy busy, the third submission replays. Where the first finished
        // before the third was made (a busy CPU, D3D12 GPU-based validation) a copy was free:
        // fewer replays then, never more. Metal replays either way.
        let replays = 3u64.saturating_sub(native_copies(&device));
        if overlapped || native_copies(&device) == 0 {
            assert_eq!(recorded.debug_replays(), replays, "{:?}", device.backend());
        } else {
            println!("{:?}: the first submission finished before the third was made", device.backend());
            assert!(recorded.debug_replays() <= replays, "{:?}", device.backend());
        }
        assert_eq!(recorded.debug_submit_count() + recorded.debug_replays(), 3, "{:?}", device.backend());
        // The same work as three one-shot lists.
        let (c2, expected) = long_on_zeros(&device, LONG_50_MS);
        for _ in 0..3 {
            c2.dispatch(64, 1, 1, &[]).unwrap();
        }
        let got = u32s(&device, &data);
        assert!(got.iter().any(|v| *v != 0), "{:?}: nothing ran", device.backend());
        assert_eq!(got, u32s(&device, &expected), "{:?}", device.backend());
        clean(&device);
    }
}

/// Breadcrumbs on (Vulkan with VK_AMD_buffer_marker: every submission of the recorded body
/// writes the same marker slot, zeroed when it begins and given the end value when it ends):
/// submissions of one recorded list in flight together, with a one-shot list between them,
/// each fence waited in order, and every submission counts once. Then a submission is waited
/// for only once the next one, about 50 ms long, has begun and zeroed the slot: it is not taken
/// for a queue reset.
#[test]
fn resubmissions_with_breadcrumbs() {
    let _busy = busy_gpu();
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in breadcrumb_devices() {
        if !device.capabilities().reusable_lists {
            println!("skipped: {:?} has no reusable command lists", device.backend());
            continue;
        }
        let backend = device.backend();
        let (c, data) = counter(&device);
        let (busy, _busy_data) = long_on_zeros(&device, 1 << 20);
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_label("tick");
        list.push_group("frame");
        list.dispatch(&busy, 64, 1, 1, &[]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        list.pop_group().unwrap();
        let recorded = list.finish().unwrap();
        for round in 0..3 {
            let mut fences = vec![device.submit_recorded(&recorded).unwrap(), device.submit_recorded(&recorded).unwrap()];
            let mut one_shot = device.create_command_list().unwrap();
            one_shot.dispatch(&busy, 64, 1, 1, &[]).unwrap();
            fences.push(device.submit(one_shot).unwrap());
            fences.push(device.submit_recorded(&recorded).unwrap());
            for (i, f) in fences.iter().enumerate() {
                f.wait().unwrap_or_else(|e| panic!("{backend:?}: round {round}, fence {i}: {e}"));
            }
        }
        assert_eq!(u32s(&device, &data), [9], "{backend:?}");
        assert_eq!(recorded.debug_replays(), 9 - recorded.debug_submit_count(), "{backend:?}");
        // The length of each submission comes from its indirect arguments: none, then 64 groups
        // of about 50 ms.
        let (long, _long_data) = long_on_zeros(&device, LONG_50_MS);
        let upload = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let args = device.create_buffer(BufferDesc { size: 12, ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.push_group("indirect");
        list.copy(&upload, &args, &CopyRegion::default()).unwrap();
        list.dispatch_indirect(&long, &args, 0, &[]).unwrap();
        list.pop_group().unwrap();
        let recorded = list.finish().unwrap();
        upload.upload(&bytes(&[0u32, 1, 1]), 0).unwrap();
        let short = device.submit_recorded(&recorded).unwrap();
        let start = std::time::Instant::now();
        while !short.is_done() {
            assert!(start.elapsed() < std::time::Duration::from_secs(10), "{backend:?}: the empty submission never completed");
            std::thread::yield_now();
        }
        upload.upload(&bytes(&[64u32, 1, 1]), 0).unwrap();
        let long_fence = device.submit_recorded(&recorded).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        short.wait().unwrap_or_else(|e| panic!("{backend:?} ({}): the earlier submission: {e}", device.debug_breadcrumb_kind()));
        long_fence.wait().unwrap_or_else(|e| panic!("{backend:?}: the later submission: {e}"));
        assert!(!device.is_lost(), "{backend:?}");
        clean(&device);
    }
}

/// Ray down from (0.25, 5, 0.25) onto the scene: `result` gets the hit distance and instance id.
const RAY_DOWN: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0.25, 5, 0.25);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
    }
    result[0] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : -1;
    result[1] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? (float)q.CommittedInstanceID() : -1;
}
"#;

/// A recorded list that builds a BLAS from vertices it uploads, a TLAS over it, and casts a ray,
/// submitted twice per round with a one-shot list building another scene between its
/// submissions, nothing waited until the round ends. The recorded builds keep their scratch
/// memory and TLAS instance uploads for the list's whole life (a one-shot build takes scratch
/// from the device's pool meanwhile), and every native submission after the first orders its
/// builds after the previous one's. The ray sees each round's triangle height.
#[test]
fn recorded_builds_between_one_shot_builds() {
    for device in reusable_devices() {
        if !device.capabilities().raytracing {
            println!("skipped: {:?} has no ray tracing", device.backend());
            continue;
        }
        let backend = device.backend();
        let triangle = |y: f32| bytes(&[0.0f32, y, 0.0, 1.0, y, 0.0, 0.0, y, 1.0]);
        let upload = device.create_buffer(BufferDesc { size: 36, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let vertices = gpu_buffer(&device, &triangle(0.0), 0);
        let geometry = [BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }];
        let blas = device.create_blas(&geometry).unwrap();
        let tlas = device.create_tlas(1).unwrap();
        let out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let shader = shaders::hlsl(RAY_DOWN, "main", "cs_6_5");
        let ray = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&upload, &vertices, &CopyRegion::default()).unwrap();
        list.build_blas(&blas, &geometry, BuildMode::Build).unwrap();
        list.build_tlas(&tlas, &[TlasInstance::new(&blas, TlasInstance::IDENTITY, 7)], BuildMode::Build).unwrap();
        list.dispatch(&ray, 1, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        // The one-shot scene: its own BLAS, TLAS and output.
        let other_vertices = gpu_buffer(&device, &triangle(-2.0), 0);
        let other_geometry = [BlasGeometry::Triangles { vertices: &other_vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }];
        let other_blas = device.create_blas(&other_geometry).unwrap();
        let other_tlas = device.create_tlas(1).unwrap();
        let other_out = gpu_buffer(&device, &bytes(&[0f32; 2]), 4);
        let other_ray = device.create_compute(&shader, ComputeDesc { srv: &[other_tlas.resource()], uav: &[&other_out], ..Default::default() }).unwrap();
        for (round, y) in [1.0f32, 2.0, 0.5].into_iter().enumerate() {
            upload.upload(&triangle(y), 0).unwrap();
            let mut fences = vec![device.submit_recorded(&recorded).unwrap()];
            let mut one_shot = device.create_command_list().unwrap();
            one_shot.build_blas(&other_blas, &other_geometry, BuildMode::Build).unwrap();
            one_shot.build_tlas(&other_tlas, &[TlasInstance::new(&other_blas, TlasInstance::IDENTITY, 3)], BuildMode::Build).unwrap();
            one_shot.dispatch(&other_ray, 1, 1, 1, &[]).unwrap();
            fences.push(device.submit(one_shot).unwrap());
            fences.push(device.submit_recorded(&recorded).unwrap());
            for f in &fences {
                f.wait().unwrap();
            }
            let got: Vec<f32> = words_of(&device, &out).into_iter().map(f32::from_le_bytes).collect();
            assert!((got[0] - (5.0 - y)).abs() < 1e-4 && got[1] == 7.0, "{backend:?}: round {round}: {got:?}");
            let other: Vec<f32> = words_of(&device, &other_out).into_iter().map(f32::from_le_bytes).collect();
            assert!((other[0] - 7.0).abs() < 1e-4 && other[1] == 3.0, "{backend:?}: round {round}, one-shot: {other:?}");
        }
        clean(&device);
    }
}

/// A recorded dispatch_rays_indirect, submitted with one-shot ones between its submissions and
/// without waiting: each keeps its own patch slots (D3D12: a native copy's patch chunks never go
/// back to the pool while the recorded list lives), and every dispatch covers what its
/// arguments say.
#[test]
fn recorded_rays_indirect_between_one_shots() {
    for device in reusable_devices() {
        if !rays_indirect_ready(&device) {
            continue;
        }
        let backend = device.backend();
        let upload = device.create_buffer(BufferDesc { size: 12, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let args = gpu_buffer(&device, &bytes(&[0u32; 3]), 4);
        let (fill, fill_dims) = (gpu_buffer(&device, &bytes(&[u32::MAX; 64]), 4), gpu_buffer(&device, &bytes(&[u32::MAX; 4]), 4));
        let (cover, dims) = (gpu_buffer(&device, &bytes(&[u32::MAX; 64]), 4), gpu_buffer(&device, &bytes(&[u32::MAX; 4]), 4));
        let rt = cover_raytracer(&device, &cover, &dims);
        let mut list = device.create_reusable_command_list().unwrap();
        list.copy(&upload, &args, &CopyRegion::default()).unwrap();
        list.copy(&fill, &cover, &CopyRegion::default()).unwrap();
        list.copy(&fill_dims, &dims, &CopyRegion::default()).unwrap();
        list.dispatch_rays_indirect(&rt, &args, 0, &[]).unwrap();
        let recorded = list.finish().unwrap();
        // The one-shot lists: another ray tracer over buffers of their own, other sizes.
        let one_shot_args = device.create_buffer(BufferDesc { size: 24, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        one_shot_args.upload(&bytes(&[4u32, 4, 1, 1, 3, 5]), 0).unwrap();
        for [x, y, z] in [[3u32, 2, 1], [5, 1, 2], [2, 2, 2]] {
            upload.upload(&bytes(&[x, y, z]), 0).unwrap();
            let mut outs = Vec::new();
            let mut fences = vec![device.submit_recorded(&recorded).unwrap()];
            for (offset, count) in [(0u64, 16u32), (12, 15)] {
                let (c, d) = (gpu_buffer(&device, &bytes(&[u32::MAX; 64]), 4), gpu_buffer(&device, &bytes(&[u32::MAX; 4]), 4));
                let other = cover_raytracer(&device, &c, &d);
                let mut one_shot = device.create_command_list().unwrap();
                one_shot.dispatch_rays_indirect(&other, &one_shot_args, offset, &[]).unwrap();
                fences.push(device.submit(one_shot).unwrap());
                fences.push(device.submit_recorded(&recorded).unwrap());
                outs.push((c, d, count, offset));
            }
            for f in &fences {
                f.wait().unwrap();
            }
            assert_eq!(u32s(&device, &cover), expected_cover(x * y * z, 64), "{backend:?}: recorded ({x}, {y}, {z})");
            assert_eq!(u32s(&device, &dims), vec![x, y, z, u32::MAX], "{backend:?}: recorded ({x}, {y}, {z})");
            for (c, d, count, offset) in outs {
                assert_eq!(u32s(&device, &c), expected_cover(count, 64), "{backend:?}: one-shot at {offset}");
                let want = if offset == 0 { vec![4, 4, 1, u32::MAX] } else { vec![1, 3, 5, u32::MAX] };
                assert_eq!(u32s(&device, &d), want, "{backend:?}: one-shot at {offset}");
            }
        }
        clean(&device);
    }
}

/// More open lists than a Metal queue has places for command buffers: the one too many is an error,
/// not a wait without end. The lists held still run, a dropped one makes room, and so does a
/// submitted one. Work outside lists (a TLAS creation) still runs meanwhile. Other backends have
/// no such limit.
#[test]
fn too_many_open_lists() {
    for device in reusable_devices() {
        let backend = device.backend();
        let (count, data) = counter(&device);
        let (done, finished) = std::sync::mpsc::channel();
        let on = device.clone();
        std::thread::spawn(move || {
            let mut lists = Vec::new();
            let refused = loop {
                if lists.len() == 600 {
                    break None;
                }
                match on.create_command_list() {
                    Ok(mut list) => {
                        list.dispatch(&count, 1, 1, 1, &[]).unwrap();
                        lists.push(list);
                    }
                    Err(e) => break Some(e),
                }
            };
            if backend == BackendKind::Metal {
                assert!(matches!(&refused, Some(Error::Backend(m)) if m.contains("not submitted")), "{refused:?}");
                assert_eq!(lists.len(), 511);
                if on.capabilities().raytracing {
                    on.create_tlas(1).unwrap();
                }
                // Again an error, then room for one: a list with a timestamp needs two.
                assert!(on.create_command_list().is_err());
                lists.pop();
                let mut one = on.create_command_list().unwrap();
                if on.capabilities().timestamps {
                    let stamps = on.create_timestamps(1).unwrap();
                    assert!(one.write_timestamp(&stamps, 0).is_err());
                }
                drop(one);
            } else {
                assert!(refused.is_none(), "{backend:?}: {refused:?}");
            }
            let held = lists.len() as u32;
            for list in lists {
                on.submit(list).unwrap();
                // Its place is back.
                on.create_command_list().unwrap();
            }
            done.send(held).unwrap();
        });
        let held = finished.recv_timeout(std::time::Duration::from_secs(60)).unwrap_or_else(|_| panic!("{backend:?}: open lists wait forever, or a panic"));
        assert_eq!(u32s(&device, &data)[0], held, "{backend:?}: the lists held ran");
        clean(&device);
    }
}

/// More lists than a Metal queue has places for command buffers (512), made and dropped without
/// a submission on one thread, whatever they recorded: each gives its place back when it drops.
/// Metal's `commandBuffer` waits forever for a place otherwise. The objects that Metal
/// autoreleases (command buffers, and encoders, which hold theirs) differ with its API
/// validation: run this with `MTL_DEBUG_LAYER=1` too.
#[test]
fn many_dropped_lists() {
    type Record = std::sync::Arc<dyn Fn(&mut CommandList) -> Result<()> + Send + Sync>;
    for device in reusable_devices() {
        let caps = device.capabilities();
        let (count, data) = counter(&device);
        let copy = gpu_buffer(&device, &bytes(&[0u32]), 4);
        let mut kinds: Vec<(&str, Record)> = vec![
            ("nothing", std::sync::Arc::new(|_| Ok(()))),
            ("a dispatch", std::sync::Arc::new(move |list| list.dispatch(&count, 1, 1, 1, &[]))),
            ("a copy", std::sync::Arc::new(move |list| list.copy(&data, &copy, &CopyRegion::default()))),
            (
                "a group",
                std::sync::Arc::new(|list| {
                    list.push_group("group");
                    list.pop_group()
                }),
            ),
        ];
        if caps.rasterizer {
            let target = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
            kinds.push((
                "a render pass",
                std::sync::Arc::new(move |list| {
                    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None })?;
                    list.end_render()
                }),
            ));
        }
        if caps.raytracing {
            let tlas = device.create_tlas(1).unwrap();
            kinds.push(("a TLAS build", std::sync::Arc::new(move |list| list.build_tlas(&tlas, &[], BuildMode::Build))));
        }
        if caps.timestamps {
            let stamps = device.create_timestamps(2).unwrap();
            kinds.push((
                "timestamps",
                std::sync::Arc::new(move |list| {
                    list.write_timestamp(&stamps, 0)?;
                    list.write_timestamp(&stamps, 1)
                }),
            ));
        }
        for (kind, record) in kinds {
            for finish in [true, false] {
                let (done, finished) = std::sync::mpsc::channel();
                let (on, record) = (device.clone(), record.clone());
                // A thread of its own: what is autoreleased in it stays until it ends. Not
                // joined when it is stuck.
                std::thread::spawn(move || {
                    for _ in 0..600 {
                        let mut list = on.create_reusable_command_list().unwrap();
                        record(&mut list).unwrap();
                        if finish {
                            list.finish().unwrap();
                        }
                    }
                    done.send(()).unwrap();
                });
                let in_time = finished.recv_timeout(std::time::Duration::from_secs(60)).is_ok();
                assert!(in_time, "{:?}: dropped lists with {kind} (finished: {finish}) kept their places in the queue, or a panic", device.backend());
            }
        }
        clean(&device);
    }
}
