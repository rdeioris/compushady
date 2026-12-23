use compushady::*;

use crate::common::{read, u32s};

const DOUBLE: &str = r#"
struct Params { add: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    output[id.x] = input[id.x] * 2u + params.add;
}
"#;

portable_test!(
    /// A uniform buffer, a read-only and a read-write storage buffer (one per binding class).
    async fn wgsl_dispatch_reads_and_writes(device) {
        if !device.capabilities().compute {
            return;
        }
        const N: usize = 256;
        let values: Vec<u32> = (0..N as u32).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&bytes, 0).unwrap();
        let input = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
        staging.copy_to(&input, &CopyRegion::default()).unwrap();
        let output = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&7u32.to_le_bytes(), 0).unwrap();

        let shader = shaders::wgsl(DOUBLE, "main");
        let compute = device
            .create_compute(&shader, ComputeDesc { cbv: &[&params], srv: &[&input], uav: &[&output], ..Default::default() })
            .unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
        compute.dispatch((N / 64) as u32, 1, 1, &[]).unwrap();

        let rb = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        output.copy_to(&rb, &CopyRegion::default()).unwrap();
        let expected: Vec<u32> = values.iter().map(|v| v * 2 + 7).collect();
        assert_eq!(u32s(&read(&rb).await), expected, "{:?}", device.backend());
    }
);

portable_test!(
    /// Dispatches see the writes of the ones before them, with no wait in between.
    async fn dispatches_run_in_order(device) {
        if !device.capabilities().compute {
            return;
        }
        const ADD: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main() { data[0] = data[0] * 3u + 1u; }
"#;
        let data = device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() }).unwrap();
        let compute = device.create_compute(&shaders::wgsl(ADD, "main"), ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
        let mut expected = 0u32;
        for _ in 0..5 {
            compute.dispatch(1, 1, 1, &[]).unwrap();
            expected = expected * 3 + 1;
        }
        let rb = device.create_buffer(BufferDesc { size: 4, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        data.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(u32s(&read(&rb).await), [expected], "{:?}", device.backend());
    }
);

portable_test!(
    async fn invalid_wgsl_is_a_shader_error(device) {
        if !device.capabilities().compute {
            return;
        }
        let shader = shaders::wgsl("@compute @workgroup_size(1) fn main() { let x: u32 = 1.5; }", "main");
        match device.create_compute(&shader, ComputeDesc::default()) {
            Err(Error::Shader { .. }) => {}
            other => panic!("{:?}: expected a shader error, got {:?}", device.backend(), other.err()),
        }
    }
);

portable_test!(
    /// The largest floats, which naga writes with digits that browsers find too large.
    async fn wgsl_with_the_largest_floats(device) {
        if !device.capabilities().compute {
            return;
        }
        const LIMITS: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@compute @workgroup_size(1)
fn main() {
    var most = -3.4028234663852886e38;
    most = max(most, data[0]);
    data[0] = most;
    data[1] = 3.4028234663852886e38;
}
"#;
        let staging = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        staging.upload(&[0; 8], 0).unwrap();
        let data = device.create_buffer(BufferDesc { size: 8, stride: 4, ..Default::default() }).unwrap();
        staging.copy_to(&data, &CopyRegion::default()).unwrap();
        let compute = device.create_compute(&shaders::wgsl(LIMITS, "main"), ComputeDesc { uav: &[&data], ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 8, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        data.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(u32s(&read(&rb).await), [0, f32::MAX.to_bits()], "{:?}", device.backend());
        assert!(device.debug_messages().is_empty(), "{:?}", device.backend());
    }
);
