//! Declared heap and bindless accesses (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md
//! §3, §9 tests 1-2): an operation on a heap or bindless pipeline with a declaration
//! (`heap_accesses`, `set_heap_accesses`) is tracked like a slot operation instead of fenced, and
//! its results are the same. On D3D12 declared operations stay in one ExecuteCommandLists segment.
//!
//! Every test skips devices without descriptor heaps or bindless pipelines. With
//! `COMPUSHADY_TEST_DEBUG=1` devices are created with validation (add
//! `COMPUSHADY_SYNC_VALIDATION=1` for D3D12 GPU-based validation), and every test fails on a
//! validation report.
mod debug_common;

use compushady::*;
use debug_common::*;

/// A heap, or `None` (and a note) where the device has none or DXC is missing.
fn heap(device: &Device, resources: u32) -> Option<DescriptorHeap> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return None;
    }
    match device.create_descriptor_heap(DescriptorHeapDesc { resources, samplers: 0 }) {
        Ok(h) => Some(h),
        Err(Error::Unsupported(m)) => {
            println!("skipped: {:?}: {m}", device.backend());
            None
        }
        Err(e) => panic!("{:?}: {e}", device.backend()),
    }
}

/// `created`, or `None` (and a note) for `Error::Unsupported`.
fn supported<T>(device: &Device, created: Result<T>) -> Option<T> {
    match created {
        Err(Error::Unsupported(m)) => {
            println!("skipped: {:?}: {m}", device.backend());
            None
        }
        other => Some(other.unwrap()),
    }
}

fn u32s(device: &Device, values: &[u32]) -> Buffer {
    gpu_buffer(device, &bytes(values), 4)
}

fn read(device: &Device, b: &Buffer) -> Vec<u32> {
    words_of(device, b).into_iter().map(u32::from_le_bytes).collect()
}

fn push(values: &[u32]) -> Vec<u8> {
    bytes(values)
}

/// On D3D12, the list's work is in one segment (no ExecuteCommandLists split).
fn one_segment(device: &Device, list: &CommandList, what: &str) {
    if device.backend() == BackendKind::D3D12 {
        assert_eq!(list.debug_segment_count(), 1, "{what}: declared operations split the list");
    }
}

/// Heap mode: `o[i] = i * 3 + 1 + push.add` into `ResourceDescriptorHeap[push.out]`.
const WRITE: &str = r#"
struct Push { uint out_index; uint add; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> o = ResourceDescriptorHeap[push.out_index];
    o[id.x] = id.x * 3 + 1 + push.add;
}
"#;

/// Heap mode: `t[i] += 1` on `ResourceDescriptorHeap[push.target]`.
const INCREMENT: &str = r#"
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[id.x] += 1;
}
"#;

/// Slots: `o[i] = s[i] * 2`.
const DOUBLE: &str = r#"
StructuredBuffer<uint> s : register(t0);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    o[id.x] = s[id.x] * 2;
}
"#;

/// Spec §9 test 2: a heap dispatch writes X (declared Write), a slot dispatch then reads it in
/// the same list, which sees the heap dispatch's values.
#[test]
fn declared_heap_write_then_read() {
    for device in devices() {
        let Some(heap) = heap(&device, 8) else { continue };
        let backend = device.backend();
        let filler = u32s(&device, &[0; 16]);
        for _ in 0..3 {
            heap.add_srv(&filler).unwrap();
        }
        let x = u32s(&device, &[0; 16]);
        let index = heap.add_uav(&x).unwrap();
        assert_eq!(index, 3);
        let Some(write) = supported(&device, device.create_compute(&shaders::hlsl(WRITE, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() })) else { continue };
        let out = u32s(&device, &[0; 16]);
        let double = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { srv: &[&x], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[(&x, HeapAccess::Write)]).unwrap();
        list.dispatch(&write, 1, 1, 1, &push(&[index, 0])).unwrap();
        list.dispatch(&double, 1, 1, 1, &[]).unwrap();
        one_segment(&device, &list, "write then read");
        device.submit(list).unwrap().wait().unwrap();
        let want: Vec<u32> = (0..16).map(|i| (i * 3 + 1) * 2).collect();
        assert_eq!(read(&device, &out), want, "{backend:?}");
        clean(&device);
    }
}

/// Heap mode: writes texture `ResourceDescriptorHeap[push.a]`, or reads it into buffer
/// `ResourceDescriptorHeap[push.b]` (`push.read`).
const TEXTURE: &str = r#"
struct Push { uint a; uint b; uint read; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (push.read == 0)
    {
        RWTexture2D<float> t = ResourceDescriptorHeap[push.a];
        t[id.xy] = id.y * 4 + id.x + 0.5;
    }
    else
    {
        Texture2D<float> t = ResourceDescriptorHeap[push.a];
        RWStructuredBuffer<float> o = ResourceDescriptorHeap[push.b];
        o[id.y * 4 + id.x] = t[id.xy] * 2;
    }
}
"#;

/// Spec §9 test 2 on a texture: dispatch 1 writes T through the heap (declared Write), dispatch
/// 2 reads T through the heap (declared Read) in the same list.
#[test]
fn declared_heap_texture_write_then_read() {
    for device in devices() {
        let Some(heap) = heap(&device, 8) else { continue };
        let backend = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, Format::R32_FLOAT)).unwrap();
        let out = gpu_buffer(&device, &bytes(&[0f32; 16]), 4);
        let (tu, ts, o) = (heap.add_uav(&t).unwrap(), heap.add_srv(&t).unwrap(), heap.add_uav(&out).unwrap());
        let Some(c) = supported(&device, device.create_compute(&shaders::hlsl(TEXTURE, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 12, ..Default::default() })) else { continue };
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[(&t, HeapAccess::Write)]).unwrap();
        list.dispatch(&c, 1, 1, 1, &push(&[tu, 0, 0])).unwrap();
        list.heap_accesses(&[(&t, HeapAccess::Read), (&out, HeapAccess::Write)]).unwrap();
        list.dispatch(&c, 1, 1, 1, &push(&[ts, o, 1])).unwrap();
        one_segment(&device, &list, "texture write then read");
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<f32> = words_of(&device, &out).into_iter().map(f32::from_le_bytes).collect();
        let want: Vec<f32> = (0..16).map(|i| (i as f32 + 0.5) * 2.0).collect();
        assert_eq!(got, want, "{backend:?}");
        clean(&device);
    }
}

/// Bindless: `dst[i] = src[i] + 1`, with UAV slots `push.src` and `push.dst`.
const PING_PONG: &str = r#"
struct Push { uint src; uint dst; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b2);
static const uint SLOTS = 2;
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> src = ResourceDescriptorHeap[2 * SLOTS + push.src];
    RWStructuredBuffer<uint> dst = ResourceDescriptorHeap[2 * SLOTS + push.dst];
    dst[id.x] = src[id.x] + 1;
}
"#;

/// 64 alternating declared bindless dispatches over two buffers: each reads the other's last
/// result. On D3D12 the list is one segment.
#[test]
fn declared_bindless_ping_pong_64() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        if !device.capabilities().bindless {
            println!("skipped: {:?} has no bindless pipelines", device.backend());
            continue;
        }
        let backend = device.backend();
        let initial: Vec<u32> = (0..16).map(|i| i * 100).collect();
        let (a, b) = (u32s(&device, &initial), u32s(&device, &[0; 16]));
        let created = device.create_compute(&shaders::hlsl(PING_PONG, "main", "cs_6_6"), ComputeDesc { uav: &[&a, &b], push_size: 8, bindless: 2, ..Default::default() });
        let Some(c) = supported(&device, created) else { continue };
        let mut list = device.create_command_list().unwrap();
        // The slots are tracked already: the declaration says nothing else is reached.
        list.set_heap_accesses(&[(&a, HeapAccess::ReadWrite), (&b, HeapAccess::ReadWrite)]).unwrap();
        for k in 0..64u32 {
            let (src, dst) = if k % 2 == 0 { (0, 1) } else { (1, 0) };
            list.dispatch(&c, 1, 1, 1, &push(&[src, dst])).unwrap();
        }
        one_segment(&device, &list, "ping-pong");
        device.submit(list).unwrap().wait().unwrap();
        let want_a: Vec<u32> = initial.iter().map(|v| v + 64).collect();
        let want_b: Vec<u32> = initial.iter().map(|v| v + 63).collect();
        assert_eq!(read(&device, &a), want_a, "{backend:?}: a");
        assert_eq!(read(&device, &b), want_b, "{backend:?}: b");
        clean(&device);
    }
}

/// A declared heap dispatch on a compute-queue list while a main-queue list writes an unrelated
/// buffer: both results are right.
#[test]
fn declared_on_compute_queue() {
    for device in devices() {
        let Some(heap) = heap(&device, 8) else { continue };
        let backend = device.backend();
        let x = u32s(&device, &[0; 16]);
        let index = heap.add_uav(&x).unwrap();
        let Some(write) = supported(&device, device.create_compute(&shaders::hlsl(WRITE, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() })) else { continue };
        let (source, y) = (u32s(&device, &(0..16).collect::<Vec<u32>>()), u32s(&device, &[0; 16]));
        let double = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { srv: &[&source], uav: &[&y], ..Default::default() }).unwrap();
        let mut compute = device.create_command_list_for(QueueKind::Compute).unwrap();
        compute.heap_accesses(&[(&x, HeapAccess::Write)]).unwrap();
        compute.dispatch(&write, 1, 1, 1, &push(&[index, 7])).unwrap();
        one_segment(&device, &compute, "compute queue");
        let mut main = device.create_command_list().unwrap();
        main.dispatch(&double, 1, 1, 1, &[]).unwrap();
        let f1 = device.submit(compute).unwrap();
        let f2 = device.submit(main).unwrap();
        f1.wait().unwrap();
        f2.wait().unwrap();
        assert_eq!(read(&device, &x), (0..16).map(|i| i * 3 + 8).collect::<Vec<u32>>(), "{backend:?}: x");
        assert_eq!(read(&device, &y), (0..16).map(|i| i * 2).collect::<Vec<u32>>(), "{backend:?}: y");
        clean(&device);
    }
}

/// A recorded list with a sticky and a one-shot declaration, submitted 3 times: every
/// submission increments twice.
#[test]
fn declared_recorded_list() {
    for device in devices() {
        if !device.capabilities().reusable_lists {
            continue;
        }
        let Some(heap) = heap(&device, 8) else { continue };
        let backend = device.backend();
        let (x, y) = (u32s(&device, &[0; 16]), u32s(&device, &[10; 16]));
        let (ix, iy) = (heap.add_uav(&x).unwrap(), heap.add_uav(&y).unwrap());
        let Some(inc) = supported(&device, device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 4, ..Default::default() })) else { continue };
        let mut list = device.create_reusable_command_list().unwrap();
        list.set_heap_accesses(&[(&x, HeapAccess::ReadWrite)]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &push(&[ix])).unwrap();
        list.heap_accesses(&[(&y, HeapAccess::ReadWrite)]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &push(&[iy])).unwrap();
        list.dispatch(&inc, 1, 1, 1, &push(&[ix])).unwrap();
        let recorded = list.finish().unwrap();
        for _ in 0..3 {
            device.submit_recorded(&recorded).unwrap().wait().unwrap();
        }
        assert_eq!(read(&device, &x), [6; 16], "{backend:?}: x");
        assert_eq!(read(&device, &y), [13; 16], "{backend:?}: y");
        clean(&device);
    }
}

/// Without declarations heap operations are fenced (and on D3D12 split into segments), with
/// the same results.
#[test]
fn undeclared_still_correct() {
    for device in devices() {
        let Some(heap) = heap(&device, 8) else { continue };
        let backend = device.backend();
        let x = u32s(&device, &[0; 16]);
        let index = heap.add_uav(&x).unwrap();
        let Some(write) = supported(&device, device.create_compute(&shaders::hlsl(WRITE, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() })) else { continue };
        let Some(inc) = supported(&device, device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 4, ..Default::default() })) else { continue };
        let out = u32s(&device, &[0; 16]);
        let double = device.create_compute(&shaders::hlsl(DOUBLE, "main", "cs_6_0"), ComputeDesc { srv: &[&x], uav: &[&out], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&write, 1, 1, 1, &push(&[index, 0])).unwrap();
        list.dispatch(&inc, 1, 1, 1, &push(&[index])).unwrap();
        list.dispatch(&double, 1, 1, 1, &[]).unwrap();
        if backend == BackendKind::D3D12 {
            assert!(list.debug_segment_count() > 1, "undeclared heap operations get segments of their own");
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read(&device, &out), (0..16).map(|i| (i * 3 + 2) * 2).collect::<Vec<u32>>(), "{backend:?}");
        clean(&device);
    }
}
