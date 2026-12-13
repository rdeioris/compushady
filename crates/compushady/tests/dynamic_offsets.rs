//! Dynamic constant-buffer offsets (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md
//! §4, §9 test 4): CBV slots `0..dynamic_cbv.len()` read a window of their buffer at the offsets
//! `CommandList::set_dynamic_offsets` sets per operation; one-shot calls read offset 0.
//!
//! Every test skips devices without `Capabilities::dynamic_constant_buffers`. With
//! `COMPUSHADY_TEST_DEBUG=1` devices are created with validation (add
//! `COMPUSHADY_SYNC_VALIDATION=1` for D3D12 GPU-based validation), and every test fails on a
//! validation report.
mod debug_common;

use compushady::*;
use debug_common::*;

/// Devices with dynamic constant buffers, when DXC is there; says why others are skipped.
fn dynamic_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
        .into_iter()
        .filter(|d| {
            let ok = d.capabilities().dynamic_constant_buffers;
            if !ok {
                println!("skipped: {:?} has no dynamic constant buffers", d.backend());
            }
            ok
        })
        .collect()
}

/// 16 records of 256 bytes: record `i` starts with `base + i` (as u32, then 0, 0, 0) and with
/// `color(i)` at byte 16 when given.
fn records(device: &Device, base: u32) -> Buffer {
    let mut data = vec![0u8; 4096];
    for i in 0..16u32 {
        data[i as usize * 256..][..4].copy_from_slice(&(base + i).to_le_bytes());
    }
    gpu_buffer(device, &data, 0)
}

fn u32s(device: &Device, values: &[u32]) -> Buffer {
    gpu_buffer(device, &bytes(values), 4)
}

fn read(device: &Device, b: &Buffer) -> Vec<u32> {
    words_of(device, b).into_iter().map(u32::from_le_bytes).collect()
}

/// `out[push.index] += value` from the dynamic constant buffer at b0.
const ADD: &str = r#"
cbuffer Record : register(b0) { uint value; };
struct Push { uint index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b1);
RWStructuredBuffer<uint> out_buffer : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_buffer[push.index] += value;
}
"#;

/// Spec §9 test 4: 16 dispatches, each at its own 256-byte record of one 4 KiB buffer; the
/// one-shot dispatch reads offset 0; the errors of spec §9.
#[test]
fn dynamic_offsets_compute() {
    for device in dynamic_devices() {
        let backend = device.backend();
        let cb = records(&device, 100);
        let out = u32s(&device, &[0; 16]);
        let c = device.create_compute(&shaders::hlsl(ADD, "main", "cs_6_0"), ComputeDesc { cbv: &[&cb], uav: &[&out], push_size: 4, dynamic_cbv: &[16], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        for i in 0..16u32 {
            list.set_dynamic_offsets(&[i * 256]).unwrap();
            list.dispatch(&c, 1, 1, 1, &i.to_le_bytes()).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read(&device, &out), (100..116).collect::<Vec<u32>>(), "{backend:?}");

        // One-shot: offset 0 (record 0) into out[3].
        c.dispatch(1, 1, 1, &3u32.to_le_bytes()).unwrap();
        assert_eq!(read(&device, &out)[3], 203, "{backend:?}: one-shot");

        let mut list = device.create_command_list().unwrap();
        assert!(matches!(list.set_dynamic_offsets(&[100]), Err(Error::Value(_))), "{backend:?}: unaligned");
        assert!(matches!(list.set_dynamic_offsets(&[0; 9]), Err(Error::Value(_))), "{backend:?}: too many");
        assert!(matches!(list.dispatch(&c, 1, 1, 1, &0u32.to_le_bytes()), Err(Error::Value(_))), "{backend:?}: no offsets set");
        list.set_dynamic_offsets(&[4096]).unwrap();
        assert!(matches!(list.dispatch(&c, 1, 1, 1, &0u32.to_le_bytes()), Err(Error::Value(_))), "{backend:?}: past the end");
        list.set_dynamic_offsets(&[0, 0]).unwrap();
        assert!(matches!(list.dispatch(&c, 1, 1, 1, &0u32.to_le_bytes()), Err(Error::Value(_))), "{backend:?}: two offsets for one");
        let nine = [16u32; 9];
        let created = device.create_compute(&shaders::hlsl(ADD, "main", "cs_6_0"), ComputeDesc { cbv: &[&cb; 9], uav: &[&out], push_size: 4, dynamic_cbv: &nine, ..Default::default() });
        assert!(matches!(created, Err(Error::Value(_))), "{backend:?}: 9 dynamic constant buffers");
        clean(&device);
    }
}

/// `out[0] = a + b * 1000`, both from dynamic constant buffers.
const TWO: &str = r#"
cbuffer A : register(b0) { uint a; };
cbuffer B : register(b1) { uint b; };
RWStructuredBuffer<uint> out_buffer : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_buffer[0] = a + b * 1000;
}
"#;

/// Spec §9 test 4: a pipeline with two dynamic constant buffers reads both at their offsets.
#[test]
fn dynamic_offsets_two_cbvs() {
    for device in dynamic_devices() {
        let backend = device.backend();
        let (a, b) = (records(&device, 0), records(&device, 50));
        let out = u32s(&device, &[0]);
        let c = device.create_compute(&shaders::hlsl(TWO, "main", "cs_6_0"), ComputeDesc { cbv: &[&a, &b], uav: &[&out], dynamic_cbv: &[16, 16], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_dynamic_offsets(&[3 * 256, 7 * 256]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read(&device, &out), [3 + 57 * 1000], "{backend:?}");
        clean(&device);
    }
}

const DRAW: &str = r#"
cbuffer Color : register(b0) { float4 color; };
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target
{
    return color;
}
"#;

/// Spec §9 test 4: four draws in one pass, each in its own quadrant (scissor) and with its own
/// colour from the dynamic constant buffer.
#[test]
fn dynamic_offsets_per_draw() {
    for device in dynamic_devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let backend = device.backend();
        let colors = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]];
        let mut data = vec![0u8; 1024];
        for (i, c) in colors.iter().enumerate() {
            data[i * 256..][..16].copy_from_slice(&bytes(c));
        }
        let cb = gpu_buffer(&device, &data, 0);
        let target = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(DRAW, "vs", "vs_6_0"), &shaders::hlsl(DRAW, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&target], cbv: &[&cb], dynamic_cbv: &[16], ..Default::default() })
            .unwrap();
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None }).unwrap();
        for i in 0..4u32 {
            list.set_scissor(Rect { x: (i % 2) * 2, y: (i / 2) * 2, width: 2, height: 2 }).unwrap();
            list.set_dynamic_offsets(&[i * 256]).unwrap();
            list.draw(&r, 3, 1, 0, 0, &[]).unwrap();
        }
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        let pixels = rb.readback2d(target.row_pitch(), 4, 4, 4).unwrap();
        for y in 0..4usize {
            for x in 0..4usize {
                let quadrant = (y / 2) * 2 + x / 2;
                let want: Vec<u8> = colors[quadrant].iter().map(|c| (c * 255.0) as u8).collect();
                assert_eq!(&pixels[(y * 4 + x) * 4..][..4], &want[..], "{backend:?}: pixel ({x}, {y})");
            }
        }
        clean(&device);
    }
}

/// Bindless: the dynamic constant buffer at b0 (a slot, not the heap), the output from the heap.
const BINDLESS: &str = r#"
cbuffer Record : register(b0) { uint value; };
struct Push { uint index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b2);
static const uint SLOTS = 2;
[numthreads(1, 1, 1)]
void main()
{
    RWStructuredBuffer<uint> o = ResourceDescriptorHeap[2 * SLOTS + 0];
    o[push.index] = value;
}
"#;

/// Plan Q2: a bindless pipeline with a dynamic constant buffer.
#[test]
fn dynamic_offsets_bindless() {
    for device in dynamic_devices() {
        if !device.capabilities().bindless {
            println!("skipped: {:?} has no bindless pipelines", device.backend());
            continue;
        }
        let backend = device.backend();
        let cb = records(&device, 100);
        let out = u32s(&device, &[0; 4]);
        let created = device.create_compute(&shaders::hlsl(BINDLESS, "main", "cs_6_6"), ComputeDesc { cbv: &[&cb], uav: &[&out], push_size: 4, bindless: 2, dynamic_cbv: &[16], ..Default::default() });
        let c = match created {
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            other => other.unwrap(),
        };
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[]).unwrap();
        for i in 0..4u32 {
            list.set_dynamic_offsets(&[(i + 5) * 256]).unwrap();
            list.dispatch(&c, 1, 1, 1, &i.to_le_bytes()).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read(&device, &out), [105, 106, 107, 108], "{backend:?}");
        clean(&device);
    }
}

/// A recorded list with dynamic offsets, submitted twice: each submission adds every record.
#[test]
fn dynamic_offsets_recorded() {
    for device in dynamic_devices() {
        if !device.capabilities().reusable_lists {
            continue;
        }
        let backend = device.backend();
        let cb = records(&device, 100);
        let out = u32s(&device, &[0; 4]);
        let c = device.create_compute(&shaders::hlsl(ADD, "main", "cs_6_0"), ComputeDesc { cbv: &[&cb], uav: &[&out], push_size: 4, dynamic_cbv: &[16], ..Default::default() }).unwrap();
        let mut list = device.create_reusable_command_list().unwrap();
        for i in 0..4u32 {
            list.set_dynamic_offsets(&[(15 - i) * 256]).unwrap();
            list.dispatch(&c, 1, 1, 1, &i.to_le_bytes()).unwrap();
        }
        let recorded = list.finish().unwrap();
        for _ in 0..2 {
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
        }
        assert_eq!(read(&device, &out), [230, 228, 226, 224], "{backend:?}");
        clean(&device);
    }
}

/// A dynamic constant buffer bound as a buffer view: the operation's offset adds to the view's.
#[test]
fn dynamic_offsets_through_a_view() {
    for device in dynamic_devices() {
        let backend = device.backend();
        let cb = records(&device, 100);
        let view = match cb.buffer_view(&BufferViewDesc { offset: 1024, size: 2048, ..Default::default() }) {
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            other => other.unwrap(),
        };
        let out = u32s(&device, &[0; 2]);
        let c = device.create_compute(&shaders::hlsl(ADD, "main", "cs_6_0"), ComputeDesc { cbv: &[&view], uav: &[&out], push_size: 4, dynamic_cbv: &[16], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.set_dynamic_offsets(&[512]).unwrap();
        list.dispatch(&c, 1, 1, 1, &0u32.to_le_bytes()).unwrap();
        // Past the view's 2048 bytes (but not the buffer's): refused.
        list.set_dynamic_offsets(&[2048]).unwrap();
        assert!(matches!(list.dispatch(&c, 1, 1, 1, &1u32.to_le_bytes()), Err(Error::Value(_))), "{backend:?}: past the view");
        // A rebind keeps the offsets working on the new buffer.
        c.bind_cbv(0, &cb).unwrap();
        list.set_dynamic_offsets(&[256]).unwrap();
        list.dispatch(&c, 1, 1, 1, &1u32.to_le_bytes()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read(&device, &out), [106, 101], "{backend:?}");
        clean(&device);
    }
}
