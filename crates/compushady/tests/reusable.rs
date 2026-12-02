//! Reusable command lists (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md
//! §8, tests 1 to 9 and 12). Every test skips devices without `Capabilities::reusable_lists`.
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
    for device in reusable_devices() {
        // About 50 ms on a desktop GPU.
        let (c, data) = long_on_zeros(&device, 25 << 20);
        let mut list = device.create_reusable_command_list().unwrap();
        list.dispatch(&c, 64, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        let fence = device.submit_recorded(&recorded).unwrap();
        drop(recorded);
        drop(c);
        fence.wait().unwrap();
        // The same work as a one-shot list.
        let (c2, expected) = long_on_zeros(&device, 25 << 20);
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
            pass.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true }], depth: None }).unwrap();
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
