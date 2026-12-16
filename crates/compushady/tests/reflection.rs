//! What a compiled shader declares (`ShaderReflection`), and pipelines refusing fewer resources
//! than their shader reads.
use compushady::shaders::{ScalarKind, ShaderReflection, ShaderStage};
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn upload(device: &Device, data: &[u32]) -> Buffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

const HLSL: &str = r#"
struct Params { uint bias; };
struct Push { uint scale; uint3 offset; float4x4 transform; float4 weights[2]; };
ConstantBuffer<Params> params : register(b0);
StructuredBuffer<uint> input : register(t0);
RWStructuredBuffer<uint> output : register(u0);
RWStructuredBuffer<uint> extra : register(u1);
[[vk::push_constant]] ConstantBuffer<Push> push;
[numthreads(4, 2, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = input[id.x] * push.scale + push.offset.y + params.bias + uint(push.transform[0][0] + push.weights[1].y);
    extra[id.x] = id.x;
}
"#;

const WGSL: &str = r#"
struct Params { bias: u32 }
struct Push { scale: u32, offset: vec3<u32>, transform: mat4x4<f32>, weights: array<vec4<f32>, 2> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read_write> extra: array<u32>;
var<immediate> push: Push;
@compute @workgroup_size(4, 2, 1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    output[id.x] = input[id.x] * push.scale + push.offset.y + params.bias + u32(push.transform[0][0] + push.weights[1].y);
    extra[id.x] = id.x;
}
"#;

fn check_common(r: &ShaderReflection, named: bool) {
    assert_eq!(r.stage, ShaderStage::Compute);
    assert_eq!(r.entry_point.as_deref(), Some("main"));
    assert_eq!(r.thread_group_size, Some([4, 2, 1]));
    let slots: Vec<_> = r.resources.iter().map(|b| (b.class, b.slot, b.count)).collect();
    assert_eq!(slots, [(BindingClass::Cbv, 0, 1), (BindingClass::Srv, 0, 1), (BindingClass::Uav, 0, 1), (BindingClass::Uav, 1, 1)]);
    assert_eq!((r.slots(BindingClass::Cbv), r.slots(BindingClass::Srv), r.slots(BindingClass::Uav), r.slots(BindingClass::Sampler)), (1, 1, 2, 0));
    if named {
        let names: Vec<_> = r.resources.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["params", "input", "output", "extra"]);
        assert_eq!(r.resource("extra").map(|b| b.slot), Some(1));
    }
}

fn check_push(r: &ShaderReflection) {
    let push = r.push_constants.as_ref().expect("push constants");
    assert_eq!(push.name, "push");
    let names: Vec<_> = push.members.iter().map(|m| (m.name.as_str(), m.ty.as_str())).collect();
    assert_eq!(names, [("scale", "uint"), ("offset", "uint3"), ("transform", "float4x4"), ("weights", "float4[2]")]);
    let scale = push.member("scale").unwrap();
    assert_eq!((scale.offset, scale.size), (0, 4));
    let offset = push.member("offset").unwrap();
    assert_eq!(offset.size, 12);
    let layout = offset.layout.unwrap();
    assert_eq!((layout.scalar, layout.scalar_size, layout.components, layout.vectors), (ScalarKind::Uint, 4, 3, 1));
    let transform = push.member("transform").unwrap();
    assert_eq!(transform.size, 64);
    let layout = transform.layout.unwrap();
    assert_eq!((layout.scalar, layout.components, layout.vectors, layout.stride), (ScalarKind::Float, 4, 4, 16));
    let weights = push.member("weights").unwrap();
    let layout = weights.layout.unwrap();
    assert_eq!((layout.components, layout.vectors, layout.stride), (4, 2, 16));
    assert_eq!(weights.size, 32);
    // Members in order, none overlapping, all inside the block.
    for pair in push.members.windows(2) {
        assert!(pair[0].offset + pair[0].size <= pair[1].offset, "{pair:?}");
    }
    assert_eq!(push.size % 4, 0);
    assert!(weights.offset + weights.size <= push.size);
    assert_eq!(r.push_size(), push.size);
}

#[test]
fn hlsl_source() {
    if !shaders::dxc::available() {
        return;
    }
    let shader = shaders::hlsl(HLSL, "main", "cs_6_0");
    let r = shader.shader_reflection().unwrap();
    check_common(&r, true);
    check_push(&r);
    // Computed once.
    assert!(std::sync::Arc::ptr_eq(&r, &shader.shader_reflection().unwrap()));
}

#[test]
fn wgsl_source() {
    let r = shaders::wgsl(WGSL, "main").shader_reflection().unwrap();
    check_common(&r, true);
    check_push(&r);
}

#[test]
fn spirv_blobs() {
    // naga's SPIR-V has no names: resources are called by their slots.
    let blob = shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Spirv).unwrap();
    let r = blob.shader_reflection().unwrap();
    check_common(&r, false);
    assert_eq!(r.resources.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["b0", "t0", "u0", "u1"]);
    assert!(r.push_constants.is_some());
    if shaders::dxc::available() {
        let blob = shaders::compile_hlsl(HLSL, "main", "cs_6_0", ShaderBinaryType::Spirv).unwrap();
        let r = blob.shader_reflection().unwrap();
        check_common(&r, true);
        check_push(&r);
        // The same through a Shader made of the blob.
        assert_eq!(*Shader::from(blob).shader_reflection().unwrap(), r);
    }
}

#[test]
fn dxil_blobs() {
    if !shaders::dxc::available() {
        return;
    }
    // DXIL keeps the push constants as one more constant buffer.
    for blob in [shaders::compile_hlsl(HLSL, "main", "cs_6_0", ShaderBinaryType::Dxil).unwrap(), shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Dxil).unwrap()] {
        let r = blob.shader_reflection().unwrap();
        assert_eq!(r.stage, ShaderStage::Compute);
        assert_eq!(r.entry_point.as_deref(), Some("main"));
        assert_eq!(r.thread_group_size, Some([4, 2, 1]));
        assert!(r.push_constants.is_none());
        let slots: Vec<_> = r.resources.iter().map(|b| (b.class, b.slot, b.count)).collect();
        assert_eq!(slots, [(BindingClass::Cbv, 0, 1), (BindingClass::Cbv, 1, 1), (BindingClass::Srv, 0, 1), (BindingClass::Uav, 0, 1), (BindingClass::Uav, 1, 1)], "{r:?}");
    }
    let r = shaders::compile_hlsl(HLSL, "main", "cs_6_0", ShaderBinaryType::Dxil).unwrap().shader_reflection().unwrap();
    assert_eq!(r.resources.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["params", "push", "input", "output", "extra"]);
}

#[test]
fn other_stages_arrays_and_libraries() {
    if !shaders::dxc::available() {
        return;
    }
    let raster = r#"
Texture2D<float4> textures[4] : register(t0);
SamplerState smp : register(s0);
float4 vs(uint id : SV_VertexID) : SV_Position { return float4(id, 0, 0, 1); }
float4 ps(float4 p : SV_Position) : SV_Target { return textures[2].Sample(smp, p.xy) + textures[1].Sample(smp, p.xy); }
"#;
    let vs = shaders::hlsl(raster, "vs", "vs_6_0").shader_reflection().unwrap();
    assert_eq!((vs.stage, vs.entry_point.as_deref(), vs.thread_group_size), (ShaderStage::Vertex, Some("vs"), None));
    assert!(vs.resources.is_empty() && vs.push_constants.is_none());
    for target in [ShaderBinaryType::Spirv, ShaderBinaryType::Dxil] {
        let ps = shaders::compile_hlsl(raster, "ps", "ps_6_0", target).unwrap().shader_reflection().unwrap();
        assert_eq!(ps.stage, ShaderStage::Pixel);
        let slots: Vec<_> = ps.resources.iter().map(|b| (b.name.as_str(), b.class, b.slot, b.count)).collect();
        assert_eq!(slots, [("textures", BindingClass::Srv, 0, 4), ("smp", BindingClass::Sampler, 0, 1)], "{target:?}");
    }
    let library = r#"
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> target : register(u0);
struct Payload { float4 color; };
[shader("raygeneration")] void gen() { RayDesc ray; ray.Origin = 0; ray.Direction = float3(0, 0, 1); ray.TMin = 0; ray.TMax = 1; Payload p; p.color = 0; TraceRay(scene, 0, 0xff, 0, 1, 0, ray, p); target[DispatchRaysIndex().xy] = p.color; }
[shader("miss")] void miss(inout Payload p) { p.color = 1; }
"#;
    let r = shaders::hlsl(library, "", "lib_6_3").shader_reflection().unwrap();
    assert_eq!((r.stage, r.entry_point.as_deref(), r.thread_group_size), (ShaderStage::Library, None, None));
    assert!(r.resource("scene").is_some() && r.resource("target").is_some());
    let dxil = shaders::compile_hlsl(library, "", "lib_6_3", ShaderBinaryType::Dxil).unwrap();
    assert!(matches!(dxil.shader_reflection(), Err(Error::Unsupported(m)) if m.contains("library")));
}

#[test]
fn blobs_that_are_not_reflected() {
    for binary_type in [ShaderBinaryType::Msl, ShaderBinaryType::Glsl, ShaderBinaryType::Wgsl, ShaderBinaryType::Dxbc] {
        let blob = ShaderBlob { binary_type, code: b"void main() {}".to_vec(), entry_point: Some("main".into()), workgroup_size: [1, 1, 1] };
        assert!(matches!(blob.shader_reflection(), Err(Error::Unsupported(m)) if m.contains("SPIR-V and DXIL")), "{binary_type:?}");
    }
    assert!(matches!(ShaderBlob::spirv(vec![0; 8]).shader_reflection(), Err(Error::Value(_))));
    assert!(matches!(ShaderBlob { binary_type: ShaderBinaryType::Dxil, code: vec![0; 64], entry_point: None, workgroup_size: [0; 3] }.shader_reflection(), Err(Error::Value(_))));
}

/// The push constants packed from the reflection reach the shader, and a pipeline given fewer
/// resources than its shader reads is refused, for sources and for the blobs that are reflected
/// (SPIR-V and DXIL).
#[test]
fn packed_push_constants_and_missing_resources() {
    let dxc = shaders::dxc::available();
    for device in devices() {
        if !device.capabilities().push_constants {
            continue;
        }
        let target = device.shader_binary_type();
        let mut shaders: Vec<(&str, Shader)> = vec![("WGSL", shaders::wgsl(WGSL, "main"))];
        if dxc {
            shaders.push(("HLSL", shaders::hlsl(HLSL, "main", "cs_6_0")));
        }
        for (language, shader) in shaders {
            let what = format!("{language} on {:?}", device.backend());
            let r = shader.shader_reflection().unwrap();
            let push = r.push_constants.as_ref().unwrap();
            let floats = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
            let weights = push.member("weights").unwrap().layout.unwrap();
            let mut weight_bytes = vec![0u8; (weights.stride + 8) as usize];
            weight_bytes[(weights.stride + 4) as usize..].copy_from_slice(&4.0f32.to_le_bytes());
            let offset: Vec<u8> = [0u32, 7, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            let bytes = push.pack(&[("scale", &3u32.to_le_bytes()), ("offset", &offset), ("transform", &floats(&[2.0])), ("weights", &weight_bytes)]).unwrap();
            assert_eq!(bytes.len() as u32, push.size);

            let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
            params.upload(&100u32.to_le_bytes(), 0).unwrap();
            let input = upload(&device, &[1, 2, 3, 4]);
            let output = upload(&device, &[0; 4]);
            let extra = upload(&device, &[9; 4]);
            let compute = device.create_compute(&shader, ComputeDesc { cbv: &[&params], srv: &[&input], uav: &[&output, &extra], push_size: push.size, ..Default::default() }).expect(&what);
            compute.dispatch(1, 1, 1, &bytes).expect(&what);
            // input * 3 + 7 + 100 + (2 + 4)
            // wgpu reads 0 for `offset.y` and `weights[1].y` whatever the layout says (HLSL and
            // WGSL alike): its values are not compared.
            let compared = device.backend() != BackendKind::Wgpu;
            if compared {
                assert_eq!(read(&device, &output), [116, 119, 122, 125], "{what}");
            }
            assert_eq!(read(&device, &extra), [0, 1, 2, 3], "{what}");

            // Fewer resources than the shader reads: as source, and as the device's blob.
            let blob = shader.compile(target).unwrap();
            let refused = |result: Result<Compute>, missing: &str, kind: &str| match result {
                Err(Error::Value(m)) => assert!(m.contains(missing) && m.contains("none is bound"), "{what} ({kind}): {m}"),
                Err(e) => panic!("{what} ({kind}): {e}"),
                Ok(_) => panic!("{what} ({kind}): created without {missing}"),
            };
            let (all_cbv, all_srv, all_uav): ([&Resource; 1], [&Resource; 1], [&Resource; 2]) = ([&params], [&input], [&output, &extra]);
            // (cbv, srv, uav) given, and the slot left without a resource.
            let cases: [(&[&Resource], &[&Resource], &[&Resource], &str); 3] = [(&all_cbv, &all_srv, &all_uav[..1], "u1"), (&all_cbv, &[], &all_uav, "t0"), (&[], &all_srv, &all_uav, "b0")];
            for (cbv, srv, uav, missing) in cases {
                let desc = || ComputeDesc { cbv, srv, uav, push_size: push.size, ..Default::default() };
                refused(device.create_compute(&shader, desc()), missing, "source");
                // MSL text has no reflection: what it reads is not known.
                if target != ShaderBinaryType::Msl {
                    refused(device.create_compute(&*blob, desc()), missing, "blob");
                }
            }
            // The blob with everything still works.
            let compute = device.create_compute(&*blob, ComputeDesc { cbv: &[&params], srv: &[&input], uav: &[&output, &extra], push_size: push.size, ..Default::default() }).expect(&what);
            compute.dispatch(1, 1, 1, &bytes).expect(&what);
            if compared {
                assert_eq!(read(&device, &output), [116, 119, 122, 125], "{what} (blob)");
            }
        }
    }
}
