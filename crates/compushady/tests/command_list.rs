//! Command lists with automatic barriers (spec docs/superpowers/specs/2026-11-28-command-lists-design.md §8).
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::best(b).ok())
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

fn gpu_u32(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read_u32(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// u0[i] = t0[i] * 2 + 1 for 64 elements.
const DOUBLE: &str = r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2 + 1; }
"#;

/// u0[i] += 1 for 64 elements.
#[allow(dead_code)] // used by the UAV barrier test (a later task)
const INCREMENT: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"#;

#[test]
fn read_after_write_between_dispatches() {
    for device in devices() {
        let a = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let b = gpu_u32(&device, &[0; 64]);
        let c = gpu_u32(&device, &[0; 64]);
        let shader = shaders::hlsl(DOUBLE, "main", "cs_6_0");
        let first = device.create_compute(&shader, ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let second = device.create_compute(&shader, ComputeDesc { srv: &[&b], uav: &[&c], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        list.dispatch(&second, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| (i * 2 + 1) * 2 + 1).collect();
        assert_eq!(read_u32(&device, &c), expected, "{:?}", device.backend());
    }
}
