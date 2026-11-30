//! Application descriptor heaps (modern bindless): one heap, stable indices, many pipelines.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

/// A heap, or None (and a note) where the device has none.
fn heap(device: &Device, desc: DescriptorHeapDesc) -> Option<DescriptorHeap> {
    match device.create_descriptor_heap(desc) {
        Ok(h) => Some(h),
        Err(Error::Unsupported(m)) => {
            eprintln!("{:?}: {m}", device.backend());
            None
        }
        Err(e) => panic!("{:?}: {e}", device.backend()),
    }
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

fn push(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// out[i] = a[i] * 10 + b[i], every buffer picked by heap index from push constants.
const ADD: &str = r#"
struct Push { uint a; uint b; uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint> a = ResourceDescriptorHeap[push.a];
    StructuredBuffer<uint> b = ResourceDescriptorHeap[push.b];
    RWStructuredBuffer<uint> o = ResourceDescriptorHeap[push.out_index];
    o[id.x] = a[id.x] * 10 + b[id.x];
}
"#;

/// out[i] += 1 through a UAV index (a second pipeline on the same heap).
const INCREMENT: &str = r#"
struct Push { uint target; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> t = ResourceDescriptorHeap[push.target];
    t[id.x] += 1;
}
"#;

fn compiles(device: &Device, shader: &Shader) -> bool {
    match shader.compile(device.shader_binary_type()) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("{:?}: cannot compile SM 6.6 heap access here: {e}", device.backend());
            false
        }
    }
}

#[test]
fn shared_heap_compute() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let Some(heap) = heap(&device, DescriptorHeapDesc { resources: 64, samplers: 4 }) else { continue };
        let backend = device.backend();
        let add = shaders::hlsl(ADD, "main", "cs_6_6");
        let increment = shaders::hlsl(INCREMENT, "main", "cs_6_6");
        if !compiles(&device, &add) {
            continue;
        }
        let a = gpu_u32(&device, &[1, 2, 3, 4]);
        let b = gpu_u32(&device, &[5, 6, 7, 8]);
        let out = gpu_u32(&device, &[0; 4]);
        let (ia, ib, io) = (heap.add_srv(&a).unwrap(), heap.add_srv(&b).unwrap(), heap.add_uav(&out).unwrap());
        assert_eq!(heap.len(), (3, 0));

        // two pipelines, one heap: no resources at creation
        let add_pipeline = device.create_compute(&add, ComputeDesc { heap: Some(&heap), push_size: 12, ..Default::default() }).unwrap();
        let inc_pipeline = device.create_compute(&increment, ComputeDesc { heap: Some(&heap), push_size: 4, ..Default::default() }).unwrap();
        add_pipeline.dispatch(1, 1, 1, &push(&[ia, ib, io])).unwrap();
        assert_eq!(read_u32(&device, &out), [15, 26, 37, 48], "{backend:?}");
        inc_pipeline.dispatch(1, 1, 1, &push(&[io])).unwrap();
        assert_eq!(read_u32(&device, &out), [16, 27, 38, 49], "{backend:?}");

        // the same buffers, other roles: just other indices
        add_pipeline.dispatch(1, 1, 1, &push(&[ib, ia, io])).unwrap();
        assert_eq!(read_u32(&device, &out), [51, 62, 73, 84], "{backend:?}");

        // in-place update of an index
        let c = gpu_u32(&device, &[100, 200, 300, 400]);
        heap.set_srv(ia, &c).unwrap();
        add_pipeline.dispatch(1, 1, 1, &push(&[ia, ib, io])).unwrap();
        assert_eq!(read_u32(&device, &out), [1005, 2006, 3007, 4008], "{backend:?}");
    }
}

#[test]
fn deferred_reuse() {
    for device in devices() {
        let Some(heap) = heap(&device, DescriptorHeapDesc { resources: 4, samplers: 0 }) else { continue };
        let a = gpu_u32(&device, &[0; 4]);
        let first = heap.add_srv(&a).unwrap();
        heap.remove(first).unwrap();
        // nothing submitted with the heap: the index is free again at once
        assert_eq!(heap.add_srv(&a).unwrap(), first);
        assert!(heap.remove(99).is_err());
        assert!(heap.set_srv(3, &a).is_err(), "set on an index not in use");
        // full
        for _ in 0..3 {
            heap.add_srv(&a).unwrap();
        }
        assert!(matches!(heap.add_srv(&a), Err(Error::Value(_))));
    }
}

#[test]
fn deferred_reuse_after_gpu_work() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let Some(heap) = heap(&device, DescriptorHeapDesc { resources: 8, samplers: 0 }) else { continue };
        let increment = shaders::hlsl(INCREMENT, "main", "cs_6_6");
        if !compiles(&device, &increment) {
            continue;
        }
        let target = gpu_u32(&device, &[0; 4]);
        let index = heap.add_uav(&target).unwrap();
        let pipeline = device.create_compute(&increment, ComputeDesc { heap: Some(&heap), push_size: 4, ..Default::default() }).unwrap();
        let mut fences = Vec::new();
        for _ in 0..50 {
            fences.push(pipeline.dispatch_submit(1, 1, 1, &push(&[index])).unwrap());
        }
        heap.remove(index).unwrap();
        let other = gpu_u32(&device, &[0; 4]);
        let reused = heap.add_uav(&other).unwrap();
        if !fences.last().unwrap().is_done() {
            assert_ne!(reused, index, "{:?}: an index still used by queued work was reused", device.backend());
        }
        fences.last().unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &target), [50; 4], "{:?}", device.backend());
        // once the work is done the removed index is free again
        let mut seen = vec![reused];
        while let Ok(i) = heap.add_uav(&other) {
            seen.push(i);
        }
        assert!(seen.contains(&index), "{:?}", device.backend());
    }
}

/// Samples texture `push.texture` with sampler `push.sampler` (both from the heaps).
const SAMPLE: &str = r#"
struct Push { uint texture; uint sampler_index; uint out_index; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(1, 1, 1)]
void main()
{
    Texture2D<float4> t = ResourceDescriptorHeap[push.texture];
    SamplerState s = SamplerDescriptorHeap[push.sampler_index];
    RWStructuredBuffer<float4> o = ResourceDescriptorHeap[push.out_index];
    o[0] = t.SampleLevel(s, float2(0.5, 0.5), 0);   // linear: the average of the 2x2 texels
    o[1] = t.SampleLevel(s, float2(1.25, 0.25), 0); // clamp: the right column
}
"#;

#[test]
fn sampler_heap() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        let Some(heap) = heap(&device, DescriptorHeapDesc { resources: 8, samplers: 4 }) else { continue };
        let shader = shaders::hlsl(SAMPLE, "main", "cs_6_6");
        if !compiles(&device, &shader) {
            continue;
        }
        let texture = device.create_texture(TextureDesc::d2(2, 2, Format::R32_FLOAT)).unwrap();
        let staging = device.create_buffer(BufferDesc { size: texture.size().max(texture.row_pitch() as u64 * 2), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let texels: Vec<u8> = [0.0f32, 1.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        staging.upload2d(&texels, texture.row_pitch(), 2, 2, 4).unwrap();
        staging.copy_to(&texture, &CopyRegion::default()).unwrap();
        let out = device.create_buffer(BufferDesc { size: 32, stride: 16, ..Default::default() }).unwrap();
        let linear_clamp = device
            .create_sampler(SamplerDesc {
                address_mode_u: AddressMode::Clamp,
                address_mode_v: AddressMode::Clamp,
                address_mode_w: AddressMode::Clamp,
                filter_min: Filter::Linear,
                filter_mag: Filter::Linear,
                ..Default::default()
            })
            .unwrap();
        let (it, io) = (heap.add_srv(&texture).unwrap(), heap.add_uav(&out).unwrap());
        let is = heap.add_sampler(&linear_clamp).unwrap();
        let pipeline = device.create_compute(&shader, ComputeDesc { heap: Some(&heap), push_size: 12, ..Default::default() }).unwrap();
        // A heap pipeline has no slots: binding one is refused up front.
        assert!(matches!(pipeline.bind_uav(0, &out), Err(Error::Value(_))), "{:?}", device.backend());
        pipeline.dispatch(1, 1, 1, &push(&[it, is, io])).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 32, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let v: Vec<f32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert!((v[0] - 0.5).abs() < 0.01, "{:?}: linear {v:?}", device.backend());
        assert!((v[4] - 1.0).abs() < 0.01, "{:?}: clamp {v:?}", device.backend());
    }
}

#[test]
fn heap_pipelines_take_no_slots() {
    for device in devices() {
        let Some(heap) = heap(&device, DescriptorHeapDesc::default()) else { continue };
        let a = gpu_u32(&device, &[0; 4]);
        let blob = ShaderBlob { code: vec![], binary_type: device.shader_binary_type(), entry_point: None, workgroup_size: [1; 3] };
        let mixed = device.create_compute(&blob, ComputeDesc { heap: Some(&heap), srv: &[&a], ..Default::default() });
        assert!(matches!(mixed, Err(Error::Value(_))), "{:?}", device.backend());
        let mixed = device.create_compute(&blob, ComputeDesc { heap: Some(&heap), bindless: 8, ..Default::default() });
        assert!(matches!(mixed, Err(Error::Value(_))), "{:?}", device.backend());
    }
}

const RASTER: &str = r#"
struct Push { uint color; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target
{
    StructuredBuffer<float4> c = ResourceDescriptorHeap[push.color];
    return c[0];
}
"#;

#[test]
fn rasterizer_with_heap() {
    if !shaders::dxc::available() {
        return;
    }
    for device in devices() {
        if !device.capabilities().rasterizer {
            continue;
        }
        let Some(heap) = heap(&device, DescriptorHeapDesc { resources: 8, samplers: 0 }) else { continue };
        let (vs, ps) = (shaders::hlsl(RASTER, "vs", "vs_6_6"), shaders::hlsl(RASTER, "ps", "ps_6_6"));
        if !compiles(&device, &ps) {
            continue;
        }
        let colors: Vec<Buffer> = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]
            .iter()
            .map(|c| {
                let bytes: Vec<u8> = c.iter().flat_map(|f| f.to_le_bytes()).collect();
                let staging = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
                staging.upload(&bytes, 0).unwrap();
                let b = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
                staging.copy_to(&b, &CopyRegion::default()).unwrap();
                b
            })
            .collect();
        let indices: Vec<u32> = colors.iter().map(|c| heap.add_srv(c).unwrap()).collect();
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], heap: Some(&heap), push_size: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        for (index, expected) in indices.iter().zip([[255u8, 0, 0, 255], [0, 0, 255, 255]]) {
            r.draw(3, 1, 0, 0, &push(&[*index])).unwrap();
            target.copy_to(&rb, &CopyRegion::default()).unwrap();
            assert_eq!(&rb.readback2d(target.row_pitch(), 8, 8, 4).unwrap()[..4], expected, "{:?}", device.backend());
        }
    }
}
