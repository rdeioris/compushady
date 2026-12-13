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

/// A compute shader storing `values` from word `first` of `args`.
fn writer(device: &Device, target: &Buffer, first: usize, values: &[u32]) -> Compute {
    let body: String = values.iter().enumerate().map(|(i, v)| format!("    args[{}] = {v};\n", first + i)).collect();
    let source = format!("RWStructuredBuffer<uint> args : register(u0);\n[numthreads(1, 1, 1)]\nvoid main()\n{{\n{body}}}\n");
    device.create_compute(&shaders::hlsl(&source, "main", "cs_6_0"), ComputeDesc { uav: &[target], ..Default::default() }).unwrap()
}

fn words(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A dispatch whose group count is produced on the GPU: one-shot calls, then both dispatches in
/// one list (which orders the write before the fetch of the arguments).
#[test]
fn dispatch_indirect_gpu_written() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for device in devices() {
        let backend = device.backend();
        let args = gpu_u32(&device, &[0; 8]);
        let buf = gpu_u32(&device, &[0; 256]);
        let c = device.create_compute(&shaders::hlsl(INCREMENT, "main", "cs_6_0"), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        // (2, 1, 1) groups at word 1: threads 0..128
        writer(&device, &args, 1, &[2, 1, 1]).dispatch(1, 1, 1, &[]).unwrap();
        c.dispatch_indirect(&args, 4, &[]).unwrap();
        let want: Vec<u32> = (0..256).map(|i| u32::from(i < 128)).collect();
        assert_eq!(words(&device, &buf), want, "{backend:?}: one-shot");

        // (3, 1, 1) groups at word 4, written and used by the same list: threads 0..192 again
        let w = writer(&device, &args, 4, &[3, 1, 1]);
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&w, 1, 1, 1, &[]).unwrap();
        list.dispatch_indirect(&c, &args, 16, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let want: Vec<u32> = (0..256).map(|i| u32::from(i < 128) + u32::from(i < 192)).collect();
        assert_eq!(words(&device, &buf), want, "{backend:?}: in a list");
    }
}

/// Multi-draws whose arguments and count are produced on the GPU, indexed or not, one-shot and
/// in a list. Draw 0 covers the left half, draw 1 the right: the count decides whether the
/// right one is drawn. Without `Capabilities::draw_indirect_count` the count is `Unsupported`.
#[test]
fn multi_draw_gpu_count() {
    if !shaders::dxc::available() {
        println!("skipped: no dxc");
        return;
    }
    for device in devices() {
        let caps = device.capabilities();
        if !caps.rasterizer {
            continue;
        }
        let backend = device.backend();
        if backend == BackendKind::D3D12 {
            assert!(caps.draw_indirect_count, "ExecuteIndirect always takes a count");
        }
        println!("{backend:?} ({}): draw_indirect_count {}", device.info().name, caps.draw_indirect_count);
        let target = device.create_texture(TextureDesc::d2(64, 32, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device
            .create_rasterizer(&shaders::hlsl(SHADER, "vs", "vs_6_0"), &shaders::hlsl(SHADER, "ps", "ps_6_0"), RasterizerDesc { rtv: &[&target], ..Default::default() })
            .unwrap();
        // Indices 0..3 are the left triangle, 3..6 the right one. `SV_VertexID` is the index on
        // every backend with a zero base vertex.
        let indices = gpu_u32(&device, &[0, 1, 2, 3, 4, 5]);

        // Non-indexed, 16 bytes each: the left triangle, then both.
        let draws = gpu_u32(&device, &[0; 8]);
        writer(&device, &draws, 0, &[3, 1, 0, 0, 6, 1, 0, 0]).dispatch(1, 1, 1, &[]).unwrap();
        // Indexed, 20 bytes each: indices 0..3, then 3..6.
        let indexed = gpu_u32(&device, &[0; 10]);
        writer(&device, &indexed, 0, &[3, 1, 0, 0, 0, 3, 1, 3, 0, 0]).dispatch(1, 1, 1, &[]).unwrap();

        // Without a count: both draws, everywhere.
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indexed_indirect(&indices, 0, IndexFormat::U32, DrawIndirect::multi(&indexed, 0, 2, 20), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, RED), "{backend:?}: indexed multi");
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indexed_indirect(&indices, 0, IndexFormat::U32, DrawIndirect::indexed(&indexed, 0), &[]).unwrap();
        assert_eq!(sides(&device, &target), (RED, BLACK), "{backend:?}: indexed single");
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        r.draw_indexed_indirect_submit(&indices, 0, IndexFormat::U32, DrawIndirect::indexed(&indexed, 20), &[]).unwrap().wait().unwrap();
        assert_eq!(sides(&device, &target), (BLACK, RED), "{backend:?}: indexed, second record");

        // The count lives at word 1 of its buffer; it starts at 0 (nothing drawn).
        let count = gpu_u32(&device, &[7, 0]);
        let counted = DrawIndirect::multi(&draws, 0, 2, 16).with_count(&count, 4);
        let counted_indexed = DrawIndirect::multi(&indexed, 0, 2, 20).with_count(&count, 4);
        if !caps.draw_indirect_count {
            assert!(matches!(r.draw_indirect(counted, &[]), Err(Error::Unsupported(_))), "{backend:?}");
            assert!(matches!(r.draw_indexed_indirect(&indices, 0, IndexFormat::U32, counted_indexed, &[]), Err(Error::Unsupported(_))), "{backend:?}");
            let mut list = device.create_command_list().unwrap();
            assert!(matches!(list.draw_indirect(&r, counted, &[]), Err(Error::Unsupported(_))), "{backend:?}: in a list");
            eprintln!("{backend:?}: no indirect draw count");
            continue;
        }
        for (n, want) in [(0, (BLACK, BLACK)), (1, (RED, BLACK)), (2, (RED, RED)), (9, (RED, RED))] {
            writer(&device, &count, 1, &[n]).dispatch(1, 1, 1, &[]).unwrap();
            r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
            r.draw_indirect(counted, &[]).unwrap();
            assert_eq!(sides(&device, &target), want, "{backend:?}: count {n}");
            r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
            r.draw_indexed_indirect(&indices, 0, IndexFormat::U32, counted_indexed, &[]).unwrap();
            assert_eq!(sides(&device, &target), want, "{backend:?}: indexed, count {n}");
        }

        // One list: the count is written, then read by the draw (a count of 1, then of 2).
        for (n, want) in [(1, (RED, BLACK)), (2, (RED, RED))] {
            let w = writer(&device, &count, 1, &[n]);
            for is_indexed in [false, true] {
                let mut list = device.create_command_list().unwrap();
                list.dispatch(&w, 1, 1, 1, &[]).unwrap();
                list.clear(&r, [0.0, 0.0, 0.0, 1.0]).unwrap();
                if is_indexed {
                    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &target, load: Load::Load, store: true, resolve: None }], depth: None }).unwrap();
                    list.set_index_buffer(&indices, 0, IndexFormat::U32).unwrap();
                    list.draw_indexed_indirect(&r, counted_indexed, &[]).unwrap();
                    list.end_render().unwrap();
                } else {
                    list.draw_indirect(&r, counted, &[]).unwrap();
                }
                device.submit(list).unwrap().wait().unwrap();
                assert_eq!(sides(&device, &target), want, "{backend:?}: list, count {n}, indexed {is_indexed}");
            }
        }

        // A stride that skips words between records (wgpu's counted draws are packed only).
        let wide = gpu_u32(&device, &[3, 1, 0, 0, 0, 0, 0, 0, 6, 1, 0, 0]);
        writer(&device, &count, 1, &[2]).dispatch(1, 1, 1, &[]).unwrap();
        r.clear([0.0, 0.0, 0.0, 1.0]).unwrap();
        match r.draw_indirect(DrawIndirect::multi(&wide, 0, 2, 32).with_count(&count, 4), &[]) {
            Ok(()) => assert_eq!(sides(&device, &target), (RED, RED), "{backend:?}: count, stride 32"),
            Err(Error::Unsupported(_)) => assert_eq!(backend, BackendKind::Wgpu, "only wgpu wants packed arguments"),
            Err(e) => panic!("{backend:?}: {e}"),
        }

        // validation
        assert!(matches!(r.draw_indirect(DrawIndirect::multi(&draws, 0, 2, 16).with_count(&count, 6), &[]), Err(Error::Value(_))));
        assert!(matches!(r.draw_indirect(DrawIndirect::multi(&draws, 0, 2, 16).with_count(&count, 8), &[]), Err(Error::Value(_))));
        assert!(matches!(r.draw_indexed_indirect(&indices, 0, IndexFormat::U32, DrawIndirect::multi(&indexed, 0, 2, 16), &[]), Err(Error::Value(_))));
        assert!(matches!(r.draw_indexed_indirect(&indices, 0, IndexFormat::U32, DrawIndirect::multi(&indexed, 0, 3, 20), &[]), Err(Error::Value(_))));
    }
}
