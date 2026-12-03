//! Buffer views at the device's view limits (`Limits::max_structured_buffer_range`,
//! `max_texel_buffer_elements`, `max_constant_buffer_range`): a view just under a limit works to
//! its last element, one just over is refused with `Error::Value` before the backend sees it
//! (past the limits drivers drop or wrap accesses without any error). Sparse buffers make the
//! 4 GiB views free on D3D12 and Vulkan; elsewhere a test runs only when its buffers are small.
mod debug_common;
use compushady::*;
use debug_common::*;

/// Largest dense buffer these tests allocate (the GPUs are shared): 1 GiB, or
/// `COMPUSHADY_TEST_VIEW_BUDGET` bytes (to run the 4 GiB views by hand on a big machine).
fn budget() -> u64 {
    std::env::var("COMPUSHADY_TEST_VIEW_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 30)
}

const STRUCTURED: &str = r#"
struct E { uint a; uint b; uint c; };
RWStructuredBuffer<E> data : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    E e; e.a = 0xA1; e.b = 0xB2; e.c = 0xC3;
    data[INDEX] = e;
}
"#;

const RAW: &str = r#"
RWByteAddressBuffer data : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    data.Store(INDEX * 4, 0xA1);
}
"#;

/// `FMT` is the texel format's SPIR-V name: MoltenVK writes no texel buffer of unknown format.
const TYPED: &str = r#"
[[vk::image_format("FMT")]] RWBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    data[INDEX] = 0xA1;
}
"#;

fn shader(src: &str, index: u64) -> Shader {
    shaders::hlsl_with(src, "main", "cs_6_0", shaders::CompileOptions { defines: vec![("INDEX".into(), index.to_string())], ..Default::default() })
}

/// A buffer of `size` bytes: sparse (only the tiles holding the last `element` bytes mapped and
/// zeroed) where the device has sparse buffers, dense when it fits `budget()`; `None` otherwise.
/// The heap of the mapped tiles is returned with it.
fn buffer(device: &Device, size: u64, stride: u32, format: Option<Format>, element: u64) -> Option<(Buffer, Option<Heap>)> {
    if device.capabilities().sparse {
        let b = device.create_buffer(BufferDesc { size, stride, format, sparse: true, ..Default::default() }).unwrap();
        let tile = b.tiles().tile_width as u64;
        let (first, last) = ((size - element) / tile, (size - 1) / tile);
        let heap = device.create_heap(HeapType::Default, 2 * tile).unwrap();
        b.bind_tiles(&[TileMapping::map(first as u32, 0, 0, &heap, 0), TileMapping::map(last as u32, 0, 0, &heap, tile)]).unwrap();
        let zero = device.create_buffer(BufferDesc { size: tile, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        zero.upload(&vec![0u8; tile as usize], 0).unwrap();
        for t in [first, last] {
            zero.copy_to(&b, &CopyRegion { size: tile.min(size - t * tile), dst_offset: t * tile, ..Default::default() }).unwrap();
        }
        return Some((b, Some(heap)));
    }
    if size > budget() {
        return None;
    }
    Some((device.create_buffer(BufferDesc { size, stride, format, ..Default::default() }).unwrap(), None))
}

/// The `len` bytes of `b` at `offset`.
fn read(device: &Device, b: &Buffer, offset: u64, len: u64) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion { size: len, src_offset: offset, ..Default::default() }).unwrap();
    rb.readback(len, 0).unwrap()
}

/// `size` bytes viewed as `element`-byte elements is just under the limit: the shader writes its
/// last element, which lands. `size + element` is just over: refused at pipeline creation,
/// rebinding and descriptor heap writes, naming `limit`.
#[allow(clippy::too_many_arguments)]
fn under_and_over(device: &Device, what: &str, src: &str, size: u64, stride: u32, format: Option<Format>, element: u64, limit: &str, expected: &[u8]) {
    let Some((under, _heap)) = buffer(device, size, stride, format, element) else {
        println!("skipped: {:?} {what}: no sparse buffers and {size} bytes is past the test budget", device.backend());
        return;
    };
    let last = size / element - 1;
    let c = device.create_compute(&shader(src, last), ComputeDesc { uav: &[&under], ..Default::default() }).unwrap();
    c.dispatch(1, 1, 1, &[]).unwrap();
    assert_eq!(read(device, &under, last * element, expected.len() as u64), expected, "{:?} {what}: the last element of a view under the limit", device.backend());
    drop(c);
    let over_size = size + element;
    let Some((over, _heap)) = buffer(device, over_size, stride, format, element) else {
        println!("skipped: {:?} {what}: over the limit is past the test budget", device.backend());
        return;
    };
    let named = |e: Error| match e {
        Error::Value(m) => assert!(m.contains(limit) && m.contains(&over_size.to_string()), "{:?} {what}: {m}", device.backend()),
        e => panic!("{:?} {what}: expected Error::Value, got {e:?}", device.backend()),
    };
    named(device.create_compute(&shader(src, 0), ComputeDesc { uav: &[&over], ..Default::default() }).err().unwrap());
    let c = device.create_compute(&shader(src, 0), ComputeDesc { uav: &[&under], ..Default::default() }).unwrap();
    named(c.bind_uav(0, &over).unwrap_err());
    named(c.bind_srv(0, &over).unwrap_err());
    if let Ok(heap) = device.create_descriptor_heap(DescriptorHeapDesc { resources: 2, samplers: 0 }) {
        named(heap.add_uav(&over).unwrap_err());
        named(heap.add_srv(&over).unwrap_err());
        heap.add_uav(&under).unwrap();
    }
    // A buffer this big can still be a CBV (its first max_constant_buffer_range bytes).
    let out = device.create_buffer(BufferDesc { size: 16, ..Default::default() }).unwrap();
    device.create_compute(&shaders::hlsl(CBUFFER, "main", "cs_6_0"), ComputeDesc { cbv: &[&over], uav: &[&out], ..Default::default() }).unwrap();
}

#[test]
fn structured_views_at_the_limit() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        let l = device.limits();
        let size = l.max_structured_buffer_range / 12 * 12;
        under_and_over(&device, "structured", STRUCTURED, size, 12, None, 12, "max_structured_buffer_range", &[0xA1, 0, 0, 0, 0xB2, 0, 0, 0, 0xC3, 0, 0, 0]);
        clean(&device);
    }
}

#[test]
fn raw_views_at_the_limit() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        let l = device.limits();
        under_and_over(&device, "raw", RAW, l.max_structured_buffer_range / 4 * 4, 0, None, 4, "max_structured_buffer_range", &[0xA1, 0, 0, 0]);
        clean(&device);
    }
}

#[test]
fn typed_views_at_the_limit() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        let l = device.limits();
        // R8_UINT on Metal, whose 2^28 texels then stay a small dense buffer; R32_UINT
        // elsewhere (sparse, or small enough).
        let (format, fmt) = if device.backend() == BackendKind::Metal { (Format::R8_UINT, "r8ui") } else { (Format::R32_UINT, "r32ui") };
        let px = format.pixel_size().unwrap() as u64;
        let texels = (l.max_texel_buffer_elements as u64).min(l.max_structured_buffer_range / px);
        let limit = if texels == l.max_texel_buffer_elements as u64 { "max_texel_buffer_elements" } else { "max_structured_buffer_range" };
        if !device.format_caps(format).storage {
            println!("skipped: {:?}: no {format:?} storage", device.backend());
            continue;
        }
        under_and_over(&device, "typed", &TYPED.replace("FMT", fmt), texels * px, 0, Some(format), px, limit, &[0xA1, 0, 0, 0][..px as usize]);
        clean(&device);
    }
}

const CBUFFER: &str = r#"
cbuffer C : register(b0) { uint4 v[4096]; };
RWByteAddressBuffer o : register(u0);
[numthreads(1, 1, 1)]
void main() { o.Store(0, v[4095].x); }
"#;

/// A buffer bigger than `max_constant_buffer_range` binds as a CBV of its first bytes: the last
/// vector of a 64 KiB cbuffer reads right (the views were invalid before: D3D12's debug layer
/// removed the device, Vulkan reported VUID-VkWriteDescriptorSet-descriptorType-00332).
#[test]
fn big_constant_buffers_show_their_first_bytes() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        let l = device.limits();
        let size = l.max_constant_buffer_range as u64 + 256;
        if size > budget() {
            println!("skipped: {:?}: max_constant_buffer_range is {}", device.backend(), l.max_constant_buffer_range);
            continue;
        }
        let mut data = vec![0u8; size as usize];
        data[65520..65524].copy_from_slice(&0x1234u32.to_le_bytes());
        let staging = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&data, 0).unwrap();
        let cb = device.create_buffer(BufferDesc { size, ..Default::default() }).unwrap();
        staging.copy_to(&cb, &CopyRegion::default()).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, ..Default::default() }).unwrap();
        let c = device.create_compute(&shaders::hlsl(CBUFFER, "main", "cs_6_0"), ComputeDesc { cbv: &[&cb], uav: &[&out], ..Default::default() }).unwrap();
        c.dispatch(1, 1, 1, &[]).unwrap();
        assert_eq!(read(&device, &out, 0, 4), 0x1234u32.to_le_bytes(), "{:?}", device.backend());
        clean(&device);
    }
}

/// D3D12 views follow the kind the shader declares: a structured buffer whose 12-byte elements
/// fit the limit, read as a ByteAddressBuffer, shows 2^32 bytes and is refused.
#[test]
fn d3d12_checks_the_declared_view() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    for device in devices() {
        if device.backend() != BackendKind::D3D12 || !device.capabilities().sparse {
            println!("skipped: {:?}: D3D12 with sparse buffers only", device.backend());
            continue;
        }
        let size = 1u64 << 32;
        assert_eq!(size / 12 * 12, (1u64 << 32) - 4);
        let b = device.create_buffer(BufferDesc { size, stride: 12, sparse: true, ..Default::default() }).unwrap();
        device.create_compute(&shader(STRUCTURED, 0), ComputeDesc { uav: &[&b], ..Default::default() }).unwrap();
        match device.create_compute(&shader(RAW, 0), ComputeDesc { uav: &[&b], ..Default::default() }) {
            Err(Error::Value(m)) => assert!(m.contains("ByteAddressBuffer") && m.contains("max_structured_buffer_range"), "{m}"),
            r => panic!("expected Error::Value, got {:?}", r.err()),
        }
        clean(&device);
    }
}
