//! Buffer range views (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §5, §9
//! test 5): a range of a buffer with its own stride or format, bound in slots, in a descriptor
//! heap and in bindless slots; writes through a view stay inside it, `GetDimensions` reports the
//! view's size, and two views of one buffer are ordered.
//!
//! View offsets are multiples of the device's `min_buffer_view_offset_alignment` (16 on D3D12, up
//! to 256 elsewhere). Every test skips backends without buffer views (`Error::Unsupported`). With
//! `COMPUSHADY_TEST_DEBUG=1` devices are created with validation (add
//! `COMPUSHADY_SYNC_VALIDATION=1` for D3D12 GPU-based validation), and every test fails on a
//! validation report.
mod debug_common;

use compushady::*;
use debug_common::*;

const SENTINEL: u32 = 0xdead_beef;

/// Devices when DXC is there.
fn view_devices() -> Vec<Device> {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return Vec::new();
    }
    devices()
}

/// A view of `b`, or `None` (and a note) where the backend has none.
fn view(b: &Buffer, desc: BufferViewDesc) -> Option<Buffer> {
    match b.buffer_view(&desc) {
        Err(Error::Unsupported(m)) => {
            println!("skipped: {m}");
            None
        }
        other => Some(other.unwrap()),
    }
}

/// Typed buffers: where the capability says so, and on wgpu, which emulates them on storage
/// buffers of words (`backend/wgpu/texel_buffers.rs`) without reporting `typed_buffers`.
fn typed(device: &Device) -> bool {
    device.capabilities().typed_buffers || device.backend() == BackendKind::Wgpu
}

/// The smallest offset past 0 a view of elements of `unit` bytes can start at on `device`.
fn first_offset(device: &Device, unit: u64) -> u64 {
    let align = device.limits().min_buffer_view_offset_alignment;
    (1..).map(|k| k * align).find(|o| o % unit == 0).unwrap()
}

/// A buffer of `words` u32 sentinels.
fn sentinels(device: &Device, words: usize, stride: u32, format: Option<Format>) -> Buffer {
    let data = bytes(&vec![SENTINEL; words]);
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&data, 0).unwrap();
    let b = device.create_buffer(BufferDesc { size: data.len() as u64, stride, format, ..Default::default() }).unwrap();
    staging.copy_to(&b, &CopyRegion::default()).unwrap();
    b
}

fn read(device: &Device, b: &Buffer) -> Vec<u32> {
    words_of(device, b).into_iter().map(u32::from_le_bytes).collect()
}

/// `got` holds `inside` at words `first..` and sentinels everywhere else.
fn check_window(got: &[u32], first: usize, inside: &[u32], what: &str) {
    for (i, v) in got.iter().enumerate() {
        let want = if (first..first + inside.len()).contains(&i) { inside[i - first] } else { SENTINEL };
        assert_eq!(*v, want, "{what}: word {i}");
    }
}

const RAW: &str = r#"
RWByteAddressBuffer b : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b.Store(id.x * 4, id.x + 1); }
"#;

#[test]
fn raw_view_offset() {
    for device in view_devices() {
        let backend = device.backend();
        let b = sentinels(&device, 256, 0, None);
        let offset = first_offset(&device, 16);
        let Some(v) = view(&b, BufferViewDesc { offset, size: 64, ..Default::default() }) else { continue };
        let c = device.create_compute(&shaders::hlsl(RAW, "main", "cs_6_0"), ComputeDesc { uav: &[&v], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        check_window(&read(&device, &b), offset as usize / 4, &(1..=16).collect::<Vec<u32>>(), &format!("{backend:?}"));
        clean(&device);
    }
}

const STRUCTURED: &str = r#"
RWStructuredBuffer<uint4> b : register(u0);
[numthreads(20, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b[id.x] = uint4(id.x, id.x + 100, id.x + 200, id.x + 300); }
"#;

#[test]
fn structured_view_offset() {
    for device in view_devices() {
        let backend = device.backend();
        let b = sentinels(&device, 512, 16, None);
        let offset = first_offset(&device, 16);
        let Some(v) = view(&b, BufferViewDesc { offset, size: 20 * 16, ..Default::default() }) else { continue };
        let c = device.create_compute(&shaders::hlsl(STRUCTURED, "main", "cs_6_0"), ComputeDesc { uav: &[&v], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        let inside: Vec<u32> = (0..20).flat_map(|i| [i, i + 100, i + 200, i + 300]).collect();
        check_window(&read(&device, &b), offset as usize / 4, &inside, &format!("{backend:?}"));
        clean(&device);
    }
}

const TYPED: &str = r#"
RWBuffer<uint> b : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { b[id.x] = id.x + 7; }
"#;

#[test]
fn typed_view_offset() {
    for device in view_devices() {
        if !typed(&device) {
            continue;
        }
        let backend = device.backend();
        let b = sentinels(&device, 256, 0, Some(Format::R32_UINT));
        let offset = first_offset(&device, 4);
        let Some(v) = view(&b, BufferViewDesc { offset, size: 64, ..Default::default() }) else { continue };
        let c = device.create_compute(&shaders::hlsl(TYPED, "main", "cs_6_0"), ComputeDesc { uav: &[&v], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        check_window(&read(&device, &b), offset as usize / 4, &(7..23).collect::<Vec<u32>>(), &format!("{backend:?}"));
        clean(&device);
    }
}

const CBV: &str = r#"
cbuffer C : register(b0) { uint4 v; };
RWStructuredBuffer<uint4> o : register(u0);
[numthreads(1, 1, 1)]
void main() { o[0] = v; }
"#;

/// A CBV view at byte 512 reads the buffer from there.
#[test]
fn cbv_view() {
    for device in view_devices() {
        let backend = device.backend();
        let data: Vec<u32> = (0..256).collect();
        let b = gpu_buffer(&device, &bytes(&data), 0);
        let Some(v) = view(&b, BufferViewDesc { offset: 512, size: 256, ..Default::default() }) else { continue };
        let out = gpu_buffer(&device, &bytes(&[0u32; 4]), 16);
        let c = device.create_compute(&shaders::hlsl(CBV, "main", "cs_6_0"), ComputeDesc { cbv: &[&v], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read(&device, &out), [128, 129, 130, 131], "{backend:?}");
        // A CBV view starts at a multiple of 256 bytes.
        if device.limits().min_buffer_view_offset_alignment <= 128 {
            let off = view(&b, BufferViewDesc { offset: 128, size: 256, ..Default::default() }).unwrap();
            assert!(matches!(device.create_compute(&shaders::hlsl(CBV, "main", "cs_6_0"), ComputeDesc { cbv: &[&off], uav: &[&out], ..Default::default() }), Err(Error::Value(_))), "{backend:?}");
        }
        clean(&device);
    }
}

const DIMENSIONS: &str = r#"
ByteAddressBuffer r : register(t0);
StructuredBuffer<uint4> s : register(t1);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    uint n, stride;
    r.GetDimensions(n);
    o[0] = n;
    s.GetDimensions(n, stride);
    o[1] = n;
    o[2] = stride;
}
"#;

const TYPED_DIMENSIONS: &str = r#"
Buffer<uint> t : register(t0);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    uint n;
    t.GetDimensions(n);
    o[0] = n;
}
"#;

/// Spec §9 test 5: `GetDimensions` of each kind reports the view's size, not the buffer's.
#[test]
fn get_dimensions_reports_view_size() {
    for device in view_devices() {
        let backend = device.backend();
        let raw = sentinels(&device, 256, 0, None);
        let structured = sentinels(&device, 512, 16, None);
        let Some(rv) = view(&raw, BufferViewDesc { offset: first_offset(&device, 16), size: 64, ..Default::default() }) else { continue };
        let sv = view(&structured, BufferViewDesc { offset: first_offset(&device, 16), size: 20 * 16, ..Default::default() }).unwrap();
        let out = gpu_buffer(&device, &bytes(&[0u32; 3]), 4);
        let c = device.create_compute(&shaders::hlsl(DIMENSIONS, "main", "cs_6_0"), ComputeDesc { srv: &[&rv, &sv], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read(&device, &out), [64, 20, 16], "{backend:?}: raw bytes, structured elements and stride");
        if typed(&device) {
            let typed = sentinels(&device, 256, 0, Some(Format::R32_UINT));
            let tv = view(&typed, BufferViewDesc { offset: first_offset(&device, 4), size: 48, ..Default::default() }).unwrap();
            let out = gpu_buffer(&device, &bytes(&[0u32]), 4);
            let c = device.create_compute(&shaders::hlsl(TYPED_DIMENSIONS, "main", "cs_6_0"), ComputeDesc { srv: &[&tv], uav: &[&out], ..Default::default() }).unwrap();
            c.dispatch(1, 1, 1, &[]).unwrap();
            assert_eq!(read(&device, &out), [12], "{backend:?}: typed elements");
        }
        clean(&device);
    }
}

/// Heap mode: `o[i] = s[i].y` (`ResourceDescriptorHeap[push.s]`, structured) into the raw
/// `ResourceDescriptorHeap[push.o]`.
const HEAP: &str = r#"
struct Push { uint s; uint o; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint4> s = ResourceDescriptorHeap[push.s];
    RWByteAddressBuffer o = ResourceDescriptorHeap[push.o];
    uint n, stride;
    s.GetDimensions(n, stride);
    o.Store(id.x * 4, s[id.x].y + n * 1000);
}
"#;

/// Two views in a descriptor heap: a structured one read, a raw one written.
#[test]
fn view_in_heap() {
    for device in view_devices() {
        let backend = device.backend();
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 4, samplers: 0 }) {
            Ok(h) => h,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            Err(e) => panic!("{backend:?}: {e}"),
        };
        let data: Vec<u32> = (0..512).collect();
        let source = gpu_buffer(&device, &bytes(&data), 16);
        let dest = sentinels(&device, 256, 0, None);
        let offset = first_offset(&device, 16);
        let Some(sv) = view(&source, BufferViewDesc { offset, size: 8 * 16, ..Default::default() }) else { continue };
        let dv = view(&dest, BufferViewDesc { offset, size: 32, ..Default::default() }).unwrap();
        let (is, io) = (heap.add_srv(&sv).unwrap(), heap.add_uav(&dv).unwrap());
        let created = device.create_compute(&shaders::hlsl(HEAP, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() });
        let c = match created {
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            other => other.unwrap(),
        };
        let mut list = device.create_command_list().unwrap();
        list.heap_accesses(&[(&sv, HeapAccess::Read), (&dv, HeapAccess::Write)]).unwrap();
        list.dispatch(&c, 1, 1, 1, &bytes(&[is, io])).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let first = offset as u32 / 4;
        let inside: Vec<u32> = (0..8).map(|i| first + i * 4 + 1 + 8000).collect();
        check_window(&read(&device, &dest), offset as usize / 4, &inside, &format!("{backend:?}"));
        clean(&device);
    }
}

/// Bindless: SRV slot 0 (structured view) read, UAV slot 0 (raw view) written.
const BINDLESS: &str = r#"
static const uint SLOTS = 1;
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint4> s = ResourceDescriptorHeap[SLOTS + 0];
    RWByteAddressBuffer o = ResourceDescriptorHeap[2 * SLOTS + 0];
    o.Store(id.x * 4, s[id.x].z);
}
"#;

#[test]
fn view_in_bindless_slot() {
    for device in view_devices() {
        let backend = device.backend();
        if !device.capabilities().bindless {
            println!("skipped: {backend:?} has no bindless pipelines");
            continue;
        }
        let data: Vec<u32> = (0..512).collect();
        let source = gpu_buffer(&device, &bytes(&data), 16);
        let dest = sentinels(&device, 256, 0, None);
        let offset = first_offset(&device, 16);
        let Some(sv) = view(&source, BufferViewDesc { offset, size: 8 * 16, ..Default::default() }) else { continue };
        let dv = view(&dest, BufferViewDesc { offset, size: 32, ..Default::default() }).unwrap();
        let created = device.create_compute(&shaders::hlsl(BINDLESS, "main", "cs_6_6"), ComputeDesc { srv: &[&sv], uav: &[&dv], bindless: 1, ..Default::default() });
        let c = match created {
            Err(Error::Unsupported(m)) => {
                println!("skipped: {backend:?}: {m}");
                continue;
            }
            other => other.unwrap(),
        };
        c.dispatch(1, 1, 1, &[]).unwrap();
        let first = offset as u32 / 4;
        let inside: Vec<u32> = (0..8).map(|i| first + i * 4 + 2).collect();
        check_window(&read(&device, &dest), offset as usize / 4, &inside, &format!("{backend:?}"));
        clean(&device);
    }
}

/// `dst[i] = src[i] + 1`.
const COPY_PLUS: &str = r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] + 1; }
"#;

/// Spec §9 test 5: two views of one buffer written in one list are ordered: a dispatch writes
/// the first view, the next reads it (into another buffer), the third writes the second view
/// from that. One operation cannot read one view and write another of the same buffer: views
/// are tracked as their whole buffer.
#[test]
fn two_views_of_one_buffer_are_ordered() {
    for device in view_devices() {
        let backend = device.backend();
        let b = sentinels(&device, 1024, 4, None);
        let input = gpu_buffer(&device, &bytes(&(0..16).collect::<Vec<u32>>()), 4);
        let middle = gpu_buffer(&device, &bytes(&[0u32; 16]), 4);
        let offset = first_offset(&device, 16);
        let Some(first) = view(&b, BufferViewDesc { offset, size: 64, ..Default::default() }) else { continue };
        let after = (offset + 64).next_multiple_of(device.limits().min_buffer_view_offset_alignment);
        let second = view(&b, BufferViewDesc { offset: after, size: 64, ..Default::default() }).unwrap();
        let shader = shaders::hlsl(COPY_PLUS, "main", "cs_6_0");
        let a = device.create_compute(&shader, ComputeDesc { srv: &[&input], uav: &[&first], ..Default::default() }).unwrap();
        let m = device.create_compute(&shader, ComputeDesc { srv: &[&first], uav: &[&middle], ..Default::default() }).unwrap();
        let c = device.create_compute(&shader, ComputeDesc { srv: &[&middle], uav: &[&second], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&a, 1, 1, 1, &[]).unwrap();
        list.dispatch(&m, 1, 1, 1, &[]).unwrap();
        list.dispatch(&c, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got = read(&device, &b);
        let (o1, o2) = (offset as usize / 4, after as usize / 4);
        assert_eq!(&got[o1..o1 + 16], &(1..17).collect::<Vec<u32>>()[..], "{backend:?}: first view");
        assert_eq!(&got[o2..o2 + 16], &(3..19).collect::<Vec<u32>>()[..], "{backend:?}: second view");
        assert!(got[..o1].iter().chain(&got[o1 + 16..o2]).chain(&got[o2 + 16..]).all(|v| *v == SENTINEL), "{backend:?}: outside the views");
        clean(&device);
    }
}
