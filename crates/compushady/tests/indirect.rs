//! Indirect draws (and dispatches): arguments read from GPU buffers.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn gpu_u32(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

/// Two triangles: vertices 0..3 on the left half, 3..6 on the right half, so a draw's vertex
/// count picks what is drawn (3: left only, 6: both). Draws start at vertex 0: whether
/// `SV_VertexID` includes a draw's first vertex differs between APIs (D3D12 does not add it).
const SHADER: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-0.9, -0.6), float2(-0.5, 0.6), float2(-0.1, -0.6) };
    return float4(p[id % 3] + float2(id >= 3 ? 1.0 : 0.0, 0), 0, 1);
}
float4 ps() : SV_Target { return float4(1, 0, 0, 1); }
"#;

/// Writes the arguments of a draw of both triangles into `args`.
const WRITER: &str = r#"
RWStructuredBuffer<uint> args : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    args[0] = 6; args[1] = 1; args[2] = 0; args[3] = 0;
}
"#;

const RED: [u8; 4] = [255, 0, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

fn sides(device: &Device, target: &Texture) -> ([u8; 4], [u8; 4]) {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    let pixels = rb.readback2d(target.row_pitch(), 64, 32, 4).unwrap();
    let at = |x: usize, y: usize| -> [u8; 4] { pixels[(y * 64 + x) * 4..][..4].try_into().unwrap() };
    (at(16, 16), at(48, 16))
}

#[test]
fn draw_indirect() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let backend = device.backend();
        let target = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(SHADER, "vs", "vs_6_0"), &shaders::hlsl(SHADER, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&target], ..Default::default() })
            .unwrap();

        // record 0: 3 vertices (left), record 1: 6 vertices (both), record 2: nothing
        let args = gpu_u32(&device, &[3, 1, 0, 0, 6, 1, 0, 0, 0, 1, 0, 0]);
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indirect(DrawIndirect::new(&args, 0), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, BLACK), "{backend:?}: single");

        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indirect(DrawIndirect::new(&args, 16), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, RED), "{backend:?}: offset");

        // records 0 and 2 in one call (stride 32 skips record 1), then all three
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indirect(DrawIndirect::multi(&args, 0, 2, 32), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, BLACK), "{backend:?}: multi, stride 32");
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indirect(DrawIndirect::multi(&args, 0, 3, 16), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, RED), "{backend:?}: multi, 3 draws");

        // arguments written by a compute shader (zeros before: nothing would be drawn)
        let gpu_args = gpu_u32(&device, &[0; 4]);
        device.create_compute(&shaders::hlsl(WRITER, "main", "cs_6_0"), ComputeDesc { uav: &[&gpu_args], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indirect(DrawIndirect::new(&gpu_args, 0), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, RED), "{backend:?}: GPU-written");

        // a GPU draw count: 1 of at most 2 (record 1, drawing both, must be skipped)
        let count = gpu_u32(&device, &[1]);
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        match r.draw_indirect(DrawIndirect { count: Some((&count, 0)), ..DrawIndirect::multi(&args, 0, 2, 16) }, &[]) {
            Ok(()) => assert_eq!(sides(&device, &target), (RED, BLACK), "{backend:?}: count"),
            Err(Error::Unsupported(_)) => eprintln!("{backend:?}: no indirect draw count"),
            Err(e) => panic!("{backend:?}: {e}"),
        }

        // validation
        assert!(matches!(r.draw_indirect(DrawIndirect::new(&args, 34), &[]), Err(Error::Value(_))));
        assert!(matches!(r.draw_indirect(DrawIndirect::multi(&args, 0, 4, 16), &[]), Err(Error::Value(_))));
        assert!(matches!(r.draw_indirect(DrawIndirect::multi(&args, 0, 2, 8), &[]), Err(Error::Value(_))));
        assert!(matches!(r.draw_indirect(DrawIndirect::new(&target, 0), &[]), Err(Error::Value(_))));
    }
}

/// `buf[i] += 1` for the 64 threads of each group.
const INCREMENT: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"#;

/// dispatch_indirect refuses an unaligned offset, a Readback buffer and an offset whose end
/// overflows (spec 2026-12-02 §10 Q6, the user's ruling), in a list (which stays usable) and as
/// a one-shot call.
#[test]
fn dispatch_indirect_refusals() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let args = gpu_u32(&device, &[0, 3, 1, 1]);
        let readback = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let buf = gpu_u32(&device, &[0; 256]);
        let c = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let mut list = device.create_command_list().unwrap();
        assert!(value(list.dispatch_indirect(&c, &args, 2, &[])), "{backend:?}: unaligned");
        assert!(value(list.dispatch_indirect(&c, &readback, 0, &[])), "{backend:?}: readback");
        assert!(value(list.dispatch_indirect(&c, &args, u64::MAX - 3, &[])), "{backend:?}: overflow");
        assert!(value(c.dispatch_indirect(&args, 2, &[])), "{backend:?}: one-shot unaligned");
        // (3, 1, 1) groups at offset 4: threads 0..192.
        list.dispatch_indirect(&c, &args, 4, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let rb = device.create_buffer(BufferDesc { size: buf.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        buf.copy_to(&rb, &CopyRegion::default()).unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let want: Vec<u32> = (0..256).map(|i| u32::from(i < 192)).collect();
        assert_eq!(got, want, "{backend:?}");
    }
}
