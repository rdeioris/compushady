//! HLSL compile options (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §6).
use compushady::shaders::{CompileOptions, IncludeDir, IncludeMap, Optimization, SpirvEnv};
use compushady::*;

fn devices() -> Vec<Device> {
    // COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu restricts the tests to one backend.
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Validation layer 1.3.280 reports a false dstSet-04611 for heap pipelines (see vulkan/heap.rs).
    let known_false = |m: &str| m.contains("VUID-VkWriteDescriptorSet-dstSet-04611");
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// Without DXC these tests cannot run: say so and return true.
fn no_dxc() -> bool {
    if shaders::dxc::available() {
        return false;
    }
    println!("skipped: no dxc");
    true
}

/// The binary types this platform builds (spec §6).
fn binary_types() -> Vec<ShaderBinaryType> {
    let mut types = vec![ShaderBinaryType::Spirv];
    if cfg!(windows) {
        types.push(ShaderBinaryType::Dxil);
    }
    if cfg!(target_vendor = "apple") {
        types.push(ShaderBinaryType::Msl);
    }
    types
}

/// Dispatch one thread of `shader` with a 16-byte UAV at u0 (structured, elements of `stride`
/// bytes: D3D12 takes the element size from it) and return its contents.
fn run(device: &Device, shader: &Shader, cbv: &[&Buffer], stride: u32) -> Vec<u32> {
    let out = device.create_buffer(BufferDesc { size: 16, stride, ..Default::default() }).unwrap();
    let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let compute = device
        .create_compute(shader, ComputeDesc { cbv, uav: &[&out], ..Default::default() })
        .unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
    compute.dispatch(1, 1, 1, &[]).unwrap();
    out.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn shader_error(r: Result<ShaderBlob>) -> (String, Vec<Diagnostic>) {
    match r {
        Err(Error::Shader { message, diagnostics }) => (message, diagnostics),
        Err(e) => panic!("expected Error::Shader, got {e:?}"),
        Ok(_) => panic!("expected Error::Shader, the shader compiled"),
    }
}

const VALUE_SHADER: &str = "RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef EXTRA
    output[0] = VALUE + 100;
#else
    output[0] = VALUE;
#endif
}
";

/// Spec §6.1.
#[test]
fn defines() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let seven = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "7"));
        let nine = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "9"));
        let extra = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "5").define("EXTRA", ""));
        assert_eq!(run(&device, &seven, &[], 4)[0], 7, "{:?}", device.backend());
        assert_eq!(run(&device, &nine, &[], 4)[0], 9, "{:?}", device.backend());
        assert_eq!(run(&device, &extra, &[], 4)[0], 105, "{:?}", device.backend());
        // A second pipeline from the same shader reuses its compile.
        assert_eq!(run(&device, &seven, &[], 4)[0], 7, "{:?}", device.backend());
        assert_eq!(seven.compile_count(), 1, "{:?}", device.backend());
        clean(&device);
    }
}

/// Spec §6.1: each shader compiles once per target.
#[test]
fn one_compile_per_target() {
    if no_dxc() {
        return;
    }
    let shader = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "1"));
    for t in binary_types() {
        shader.compile(t).unwrap();
        shader.compile(t).unwrap();
    }
    assert_eq!(shader.compile_count(), binary_types().len());
}

/// The error is on line 7, column 5.
const BROKEN: &str = "RWStructuredBuffer<uint> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = 1;
    missing = 2;
}
";

/// Spec §6.4: the main file's name.
#[test]
fn named_source_diagnostics() {
    if no_dxc() {
        return;
    }
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(BROKEN, "main", "cs_6_0", &CompileOptions::default().name("pass.hlsl"), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("pass.hlsl"), 7, 5, Severity::Error), "{t:?}: {message}");
        // A name that looks like an option is still the file (DXC gets "./-x.hlsl").
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(BROKEN, "main", "cs_6_0", &CompileOptions::default().name("-x.hlsl"), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("-x.hlsl"), 7, 5, Severity::Error), "{t:?}: {message}");
        shaders::compile_hlsl_with(VALUE_SHADER, "main", "cs_6_0", &CompileOptions::default().name("-x.hlsl").define("VALUE", "1"), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
}

/// Spec §6.4: `#line` before appended code.
#[test]
fn line_directives() {
    if no_dxc() {
        return;
    }
    let source = "RWStructuredBuffer<uint> output : register(u0);\n#line 1 \"override.hlsl\"\n[numthreads(1, 1, 1)]\nvoid main()\n{   missing = 2; }\n";
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default(), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column), (Some("override.hlsl"), 3, 5), "{t:?}: {message}");
    }
}

/// Spec §6.4: a shader that only warns (implicit truncation).
#[test]
fn warnings_as_errors() {
    if no_dxc() {
        return;
    }
    let source = "RWStructuredBuffer<float2> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    float4 v = float4(1, 2, 3, 4);
    float2 t = v;
    output[0] = t;
}
";
    for t in binary_types() {
        shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default(), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default().warnings_as_errors(), t));
        assert!(diagnostics.iter().any(|d| d.severity == Severity::Error && d.line == 6), "{t:?}: {message}");
    }
}

/// Spec §6.6: `hlsl_version`.
#[test]
fn hlsl_version() {
    if no_dxc() {
        return;
    }
    let source = "template<typename T> T twice(T x) { return x * 2; }
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = twice(21u); }
";
    for t in binary_types() {
        shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default(), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
        // HLSL 2018 has no templates: the first error is on the template's line.
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default().hlsl_version(2018), t));
        assert_eq!(diagnostics[0].line, 1, "{t:?}: {message}");
    }
}

/// Spec §6.6: `row_major`. The constant holds 0..15; `mul(m, (1, 0, 0, 0))` is the matrix's first
/// column: memory column 0 (0, 1, 2, 3) when column-major, every fourth value (0, 4, 8, 12) when
/// row-major.
#[test]
fn row_major() {
    if no_dxc() {
        return;
    }
    let source = "cbuffer Params : register(b0) { float4x4 m; };
RWStructuredBuffer<float4> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = mul(m, float4(1, 0, 0, 0)); }
";
    for device in devices() {
        let params = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        params.upload(&(0..16).flat_map(|i| (i as f32).to_le_bytes()).collect::<Vec<u8>>(), 0).unwrap();
        let floats = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let column = floats(run(&device, &shaders::hlsl_with(source, "main", "cs_6_0", CompileOptions::default()), &[&params], 16));
        let row = floats(run(&device, &shaders::hlsl_with(source, "main", "cs_6_0", CompileOptions::default().row_major()), &[&params], 16));
        assert_eq!(column, vec![0.0, 1.0, 2.0, 3.0], "{:?}", device.backend());
        assert_eq!(row, vec![0.0, 4.0, 8.0, 12.0], "{:?}", device.backend());
        clean(&device);
    }
}

/// The four-character codes of a DXIL container's parts.
fn dxil_parts(code: &[u8]) -> Vec<[u8; 4]> {
    let u32_at = |o: usize| u32::from_le_bytes(code[o..o + 4].try_into().unwrap()) as usize;
    assert_eq!(&code[0..4], b"DXBC");
    (0..u32_at(28)).map(|p| code[u32_at(32 + p * 4)..][..4].try_into().unwrap()).collect()
}

/// Spec §6.6: `debug_info`. SPIR-V gets the extended debug info only for Vulkan 1.2 or later
/// (DXC's default target is Vulkan 1.0), so the SPIR-V case sets it.
#[test]
fn debug_info() {
    if no_dxc() {
        return;
    }
    let source = VALUE_SHADER.replace("VALUE", "1");
    let debug = CompileOptions::default().debug_info();
    let compile = |o: &CompileOptions, t| shaders::compile_hlsl_with(&source, "main", "cs_6_0", o, t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    if cfg!(windows) {
        assert!(!dxil_parts(&compile(&CompileOptions::default(), ShaderBinaryType::Dxil).code).contains(b"ILDB"));
        assert!(dxil_parts(&compile(&debug, ShaderBinaryType::Dxil).code).contains(b"ILDB"));
    }
    let has_debug_info = |code: &[u8]| code.windows(28).any(|w| w == b"NonSemantic.Shader.DebugInfo");
    assert!(!has_debug_info(&compile(&CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv).code));
    assert!(has_debug_info(&compile(&debug.clone().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv).code));
    if cfg!(target_vendor = "apple") {
        compile(&debug, ShaderBinaryType::Msl);
    }
}

/// Spec §6.6: `O0` compiles and runs.
#[test]
fn optimization_o0() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let shader = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "7").optimization(Optimization::O0));
        assert_eq!(run(&device, &shader, &[], 4)[0], 7, "{:?}", device.backend());
        clean(&device);
    }
}

/// Spec §6.6: `spirv_env` (SPIR-V header version word: 1.3 for Vulkan 1.1, 1.6 for 1.3).
#[test]
fn spirv_env() {
    if no_dxc() {
        return;
    }
    let source = VALUE_SHADER.replace("VALUE", "1");
    let version = |env| {
        let code = shaders::compile_hlsl_with(&source, "main", "cs_6_0", &CompileOptions::default().spirv_env(env), ShaderBinaryType::Spirv).unwrap().code;
        u32::from_le_bytes(code[4..8].try_into().unwrap())
    };
    assert_eq!(version(SpirvEnv::Vulkan1_1), 0x0001_0300);
    assert_eq!(version(SpirvEnv::Vulkan1_3), 0x0001_0600);
    // A target in the raw API's extra_args wins over the option.
    let options = CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_1);
    let code = shaders::dxc::compile_with_options(&source, "main", "cs_6_0", shaders::dxc::DxcOutput::Spirv, &["-fspv-target-env=vulkan1.3"], &options).unwrap();
    assert_eq!(u32::from_le_bytes(code[4..8].try_into().unwrap()), 0x0001_0600);
}

/// An IncludeMap that counts the files it is asked for.
struct Counting {
    files: IncludeMap,
    calls: std::sync::atomic::AtomicUsize,
}

impl Counting {
    fn new(files: IncludeMap) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self { files, calls: Default::default() })
    }
    fn take(&self) -> usize {
        self.calls.swap(0, std::sync::atomic::Ordering::SeqCst)
    }
}

impl shaders::IncludeResolver for Counting {
    fn resolve(&self, path: &str) -> Option<String> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.files.resolve(path)
    }
}

/// Ray queries only an include uses cost a second compile (one resolver call each) for the
/// automatic Vulkan 1.2; an explicit `spirv_env` skips the include scan and that compile.
#[test]
fn explicit_spirv_env_skips_the_include_scan() {
    if no_dxc() {
        return;
    }
    let counting = Counting::new(IncludeMap::new([("lib/trace.hlsl", TRACE_LIB)]));
    let options = CompileOptions::default().includes(counting.clone());
    shaders::compile_hlsl_with(TRACING, "main", "cs_6_5", &options, ShaderBinaryType::Spirv).unwrap();
    assert_eq!(counting.take(), 2);
    let spirv = shaders::compile_hlsl_with(TRACING, "main", "cs_6_5", &options.clone().spirv_env(SpirvEnv::Vulkan1_2), ShaderBinaryType::Spirv).unwrap();
    assert_eq!(counting.take(), 1);
    assert_eq!(u32::from_le_bytes(spirv.code[4..8].try_into().unwrap()), 0x0001_0500);
}

/// HLSL 2018 ray tracing libraries compile for D3D12 and Vulkan; Metal's emulation, which is
/// HLSL 2021 code, refuses them when they are compiled.
#[test]
fn library_hlsl_version() {
    if no_dxc() {
        return;
    }
    let library = "RWStructuredBuffer<float> result : register(u0);\n[shader(\"raygeneration\")]\nvoid raygen() { result[0] = 1; }\n";
    let options = CompileOptions::default().hlsl_version(2018);
    let mut types = vec![ShaderBinaryType::Spirv];
    if cfg!(windows) {
        types.push(ShaderBinaryType::Dxil);
    }
    for t in types {
        shaders::compile_hlsl_with(library, "", "lib_6_3", &options, t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
    match shaders::compile_hlsl_with(library, "", "lib_6_3", &options, ShaderBinaryType::Msl) {
        Err(Error::Unsupported(message)) => assert!(message.contains("HLSL 2021"), "{message}"),
        other => panic!("expected Error::Unsupported, got {:?}", other.map(|_| ())),
    }
    shaders::compile_hlsl_with(library, "", "lib_6_3", &CompileOptions::default().hlsl_version(2021), ShaderBinaryType::Msl).unwrap();
}

/// Spec §3.2: an explicit target overrides the automatic Vulkan 1.2 for ray queries.
#[test]
fn explicit_spirv_env_on_ray_queries() {
    if no_dxc() {
        return;
    }
    let source = "RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 1;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    output[0] = q.CommittedStatus();
}
";
    // DXC 1.9 emits SPV_KHR_ray_query at older targets without an error: the SPIR-V version word is what shows the explicit target won.
    let version = |o: &CompileOptions| {
        let code = shaders::compile_hlsl_with(source, "main", "cs_6_5", o, ShaderBinaryType::Spirv).unwrap().code;
        u32::from_le_bytes(code[4..8].try_into().unwrap())
    };
    assert_eq!(version(&CompileOptions::default()), 0x0001_0500);
    assert_eq!(version(&CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_2)), 0x0001_0500);
    assert_eq!(version(&CompileOptions::default().spirv_env(SpirvEnv::Vulkan1_1)), 0x0001_0300);
}

/// Spec §6.7: reflection under defines.
#[test]
fn reflection_under_defines() {
    if no_dxc() {
        return;
    }
    let source = "#ifdef USE_EXTRA
StructuredBuffer<uint> extra : register(t0);
#endif
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef USE_EXTRA
    output[0] = extra[0];
#else
    output[0] = 1;
#endif
}
";
    let with = CompileOptions::default().define("USE_EXTRA", "");
    assert!(shaders::reflect_hlsl_with(source, "main", "cs_6_0", &with).unwrap().get("extra").is_some());
    assert!(shaders::reflect_hlsl_with(source, "main", "cs_6_0", &CompileOptions::default()).unwrap().get("extra").is_none());
    assert!(shaders::hlsl_with(source, "main", "cs_6_0", with).reflect().unwrap().get("extra").is_some());
}

const INCLUDING: &str = "#include \"lib/a.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A() * 100 + B() * 10 + 1; }
";
const LIB_A: &str = "#include \"b.hlsl\"\nuint A() { return 2; }\n";
const LIB_B: &str = "uint B() { return 3; }\n";

/// Spec §6.2: `lib/a.hlsl` includes `b.hlsl`, which resolves next to it as `lib/b.hlsl`.
#[test]
fn include_map() {
    if no_dxc() {
        return;
    }
    let files = IncludeMap::new([("lib/a.hlsl", LIB_A), ("lib/b.hlsl", LIB_B)]);
    for t in binary_types() {
        shaders::compile_hlsl_with(INCLUDING, "main", "cs_6_0", &CompileOptions::default().includes(files.clone()), t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
    for device in devices() {
        let shader = shaders::hlsl_with(INCLUDING, "main", "cs_6_0", CompileOptions::default().includes(files.clone()));
        assert_eq!(run(&device, &shader, &[], 4)[0], 231, "{:?}", device.backend());
        clean(&device);
    }
}

/// Spec §4: includes resolve relative to the main file's directory.
#[test]
fn includes_follow_the_name() {
    if no_dxc() {
        return;
    }
    let source = "#include \"common.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = C(); }
";
    let options = CompileOptions::default().name("passes/lights.hlsl").includes(IncludeMap::new([("passes/common.hlsl", "uint C() { return 4; }\n")]));
    for device in devices() {
        assert_eq!(run(&device, &shaders::hlsl_with(source, "main", "cs_6_0", options.clone()), &[], 4)[0], 4, "{:?}", device.backend());
        clean(&device);
    }
}

/// Spec §6.2: a missing include is reported at the including line of `lib/a.hlsl`.
#[test]
fn missing_include() {
    if no_dxc() {
        return;
    }
    let files = IncludeMap::new([("lib/a.hlsl", "uint A() { return 2; }\n#include \"missing.hlsl\"\n")]);
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(INCLUDING, "main", "cs_6_0", &CompileOptions::default().includes(files.clone()), t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.severity), (Some("lib/a.hlsl"), 2, Severity::Error), "{t:?}: {message}");
    }
}

/// Spec §6.4: an error inside an include also has a note for the include chain.
#[test]
fn include_chain_note() {
    if no_dxc() {
        return;
    }
    let source = "#include \"lib/bad.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = Bad(); }
";
    let options = CompileOptions::default().name("main.hlsl").includes(IncludeMap::new([("lib/bad.hlsl", "uint Bad()\n{\n    return missing;\n}\n")]));
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(source, "main", "cs_6_0", &options, t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.column, d.severity), (Some("lib/bad.hlsl"), 3, 12, Severity::Error), "{t:?}: {message}");
        assert!(diagnostics.iter().any(|d| d.severity == Severity::Note && d.file.as_deref() == Some("main.hlsl") && d.line == 1), "{t:?}: {diagnostics:#?}");
    }
}

/// Spec §6.3: files on disk, and `..` past the root resolving to nothing although the file exists.
#[test]
fn include_dir() {
    if no_dxc() {
        return;
    }
    let base = std::env::temp_dir().join(format!("compushady-includedir-{}", std::process::id()));
    let root = base.join("root");
    std::fs::create_dir_all(root.join("lib")).unwrap();
    std::fs::write(root.join("lib").join("a.hlsl"), LIB_A).unwrap();
    std::fs::write(root.join("lib").join("b.hlsl"), LIB_B).unwrap();
    std::fs::write(base.join("outside.hlsl"), "uint A() { return 2; }\nuint B() { return 3; }\n").unwrap();
    let options = CompileOptions::default().includes(IncludeDir::new(&root));
    for device in devices() {
        assert_eq!(run(&device, &shaders::hlsl_with(INCLUDING, "main", "cs_6_0", options.clone()), &[], 4)[0], 231, "{:?}", device.backend());
        clean(&device);
    }
    let escaping = INCLUDING.replace("lib/a.hlsl", "../outside.hlsl");
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(&escaping, "main", "cs_6_0", &options, t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.severity), (Some("<source>"), 1, Severity::Error), "{t:?}: {message}");
        assert!(message.contains("outside.hlsl"), "{t:?}: {message}");
    }
    // A file that isn't UTF-8 says so, at the file.
    std::fs::write(root.join("lib").join("latin1.hlsl"), b"uint A() { return 2; } // caf\xe9\n").unwrap();
    let latin1 = INCLUDING.replace("lib/a.hlsl", "lib/latin1.hlsl");
    for t in binary_types() {
        let (message, diagnostics) = shader_error(shaders::compile_hlsl_with(&latin1, "main", "cs_6_0", &options, t));
        let d = &diagnostics[0];
        assert_eq!((d.file.as_deref(), d.line, d.severity), (Some("lib/latin1.hlsl"), 1, Severity::Error), "{t:?}: {message}");
        assert!(d.message.contains("lib/latin1.hlsl is not valid UTF-8"), "{t:?}: {message}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A device-local buffer holding `data` (copied from tests/raytracing.rs).
fn gpu_buffer(device: &Device, data: &[u8]) -> Buffer {
    let staging = device.create_buffer(BufferDesc { size: data.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(data, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: data.len() as u64, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

/// Ray queries used only by an include: the main source says nothing about them.
const TRACE_LIB: &str = "RaytracingAccelerationStructure scene : register(t0);
uint Hit(float3 origin)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1 : 0;
}
";
const TRACING: &str = "#include \"lib/trace.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = Hit(float3(0.25, 5, 0.25)) * 10 + Hit(float3(50, 5, 0)); }
";

/// Ray queries that only an include uses still get compushady's automatic Vulkan 1.2 target.
#[test]
fn ray_queries_in_an_include() {
    if no_dxc() {
        return;
    }
    let options = CompileOptions::default().includes(IncludeMap::new([("lib/trace.hlsl", TRACE_LIB)]));
    let spirv = shaders::compile_hlsl_with(TRACING, "main", "cs_6_5", &options, ShaderBinaryType::Spirv).unwrap();
    // The SPIR-V header's version word: 1.5 is what Vulkan 1.2 gives.
    assert_eq!(u32::from_le_bytes(spirv.code[4..8].try_into().unwrap()), 0x0001_0500);
    for device in devices().into_iter().filter(|d| d.backend() == BackendKind::Vulkan) {
        if !device.capabilities().raytracing {
            println!("skipped: {:?} has no ray queries", device.backend());
            continue;
        }
        let triangle: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let vertices = gpu_buffer(&device, &triangle);
        let blas = device
            .create_blas(&[BlasGeometry::Triangles { vertices: &vertices, vertex_offset: 0, vertex_stride: 12, vertex_count: 3, indices: None, index_offset: 0, index_count: 0 }])
            .unwrap();
        let tlas = device.create_tlas(1).unwrap();
        tlas.build(&[TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)]).unwrap();
        let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let shader = shaders::hlsl_with(TRACING, "main", "cs_6_5", options.clone());
        let compute = device.create_compute(&shader, ComputeDesc { srv: &[tlas.resource()], uav: &[&out], ..Default::default() }).unwrap();
        compute.dispatch(1, 1, 1, &[]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        // The first ray hits the triangle, the second misses it.
        assert_eq!(u32::from_le_bytes(rb.readback(0, 0).unwrap()[0..4].try_into().unwrap()), 10);
        clean(&device);
    }
}

/// Spec §6.6: `enable_16bit_types` compiles a `float16_t` buffer shader for every binary type
/// and runs where `shader_16bit` is true (f16 0.5 = 0x3800, 1.5 = 0x3E00).
#[test]
fn sixteen_bit_types() {
    if no_dxc() {
        return;
    }
    let source = "struct Half2 { float16_t2 v; };
RWStructuredBuffer<Half2> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0].v = float16_t2(0.5, 1.5); }
";
    let options = CompileOptions::default().enable_16bit_types();
    for t in binary_types() {
        shaders::compile_hlsl_with(source, "main", "cs_6_2", &options, t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
    for device in devices() {
        if !device.capabilities().shader_16bit {
            println!("skipped: {:?} has no 16-bit shader types", device.backend());
            continue;
        }
        assert_eq!(run(&device, &shaders::hlsl_with(source, "main", "cs_6_2", options.clone()), &[], 4)[0], 0x3E00_3800, "{:?}", device.backend());
        clean(&device);
    }
}

/// A 16-bit push constant (StoragePushConstant16) runs on Vulkan where storagePushConstant16 is
/// enabled, and is refused with Error::Unsupported naming the feature where it is not.
#[test]
fn sixteen_bit_push_constants() {
    if no_dxc() {
        return;
    }
    let source = "struct Push { float16_t2 v; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = uint(asuint16(push.v.x)) | (uint(asuint16(push.v.y)) << 16); }
";
    let shader = shaders::hlsl_with(source, "main", "cs_6_2", CompileOptions::default().enable_16bit_types());
    for device in devices() {
        if device.backend() != BackendKind::Vulkan {
            println!("skipped: {:?} (the test is about Vulkan's storagePushConstant16)", device.backend());
            continue;
        }
        if !device.capabilities().shader_16bit {
            println!("skipped: {:?} has no 16-bit shader types", device.backend());
            continue;
        }
        let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let compute = match device.create_compute(&shader, ComputeDesc { uav: &[&out], push_size: 4, ..Default::default() }) {
            Err(Error::Unsupported(m)) if m.contains("storagePushConstant16") => {
                println!("skipped: {:?} has no storagePushConstant16 ({m})", device.backend());
                continue;
            }
            r => r.unwrap_or_else(|e| panic!("{:?}: {e}", device.backend())),
        };
        // f16 0.5 = 0x3800, 1.5 = 0x3E00.
        compute.dispatch(1, 1, 1, &[0x00, 0x38, 0x00, 0x3E]).unwrap();
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        let value = u32::from_le_bytes(rb.readback(0, 0).unwrap()[..4].try_into().unwrap());
        assert_eq!(value, 0x3E00_3800, "{:?}", device.backend());
        clean(&device);
    }
}

/// Spec §6.6: `debug_info` pipelines run. SPIR-V for Vulkan 1.2 carries
/// NonSemantic.Shader.DebugInfo (SPV_KHR_non_semantic_info): with COMPUSHADY_TEST_DEBUG=1 the
/// validation layers check that the device enabled VK_KHR_shader_non_semantic_info.
#[test]
fn debug_info_pipelines() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        if device.backend() == BackendKind::Wgpu {
            println!("skipped: {:?} (naga's SPIR-V front end does not take SPIR-V debug info)", device.backend());
            continue;
        }
        let shader = shaders::hlsl_with(VALUE_SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", "7").debug_info().spirv_env(SpirvEnv::Vulkan1_2));
        assert_eq!(run(&device, &shader, &[], 4)[0], 7, "{:?}", device.backend());
        clean(&device);
    }
}

/// The pixel at (`x`, `y`) of an RGBA8 texture (from tests/rasterizer.rs).
fn pixel(device: &Device, target: &Texture, x: u32, y: u32) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    target.copy_to(&rb, &CopyRegion::default()).unwrap();
    let w = target.info().width();
    let all = rb.readback2d(target.row_pitch(), w, target.info().height(), 4).unwrap();
    all[((y * w + x) * 4) as usize..][..4].to_vec()
}

/// A full-screen triangle whose colour comes from an include and a define.
const RASTER_SHADER: &str = "#include \"color.hlsl\"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    return float4(p[id], 0, 1);
}
float4 ps() : SV_Target { return Color(); }
";

/// Options and includes reach vertex and pixel shaders as they reach compute shaders.
#[test]
fn rasterizer_with_options() {
    if no_dxc() {
        return;
    }
    let options = CompileOptions::default().define("GREEN", "51").includes(IncludeMap::new([("color.hlsl", "float4 Color() { return float4(1, GREEN / 255.0, 0, 1); }\n")]));
    for device in devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no rasterizer", device.backend());
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let vs = shaders::hlsl_with(RASTER_SHADER, "vs", "vs_6_0", options.clone());
        let ps = shaders::hlsl_with(RASTER_SHADER, "ps", "ps_6_0", options.clone());
        let r = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
        r.clear([0.0, 0.0, 0.0, 0.0]).unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        assert_eq!(pixel(&device, &target, 4, 4), [255, 51, 0, 255], "{:?}", device.backend());
        clean(&device);
    }
}

/// A `half` interpolant from the vertex to the pixel shader (16-bit stage IO).
const HALF_VARYING: &str = "struct V { float4 position : SV_Position; half4 color : COLOR; };
V vs(uint id : SV_VertexID)
{
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    V v;
    v.position = float4(p[id], 0, 1);
    v.color = half4(1, 0, 1, 1);
    return v;
}
float4 ps(V v) : SV_Target { return v.color; }
";

/// 16-bit stage inputs/outputs render where the device has them; a Vulkan device without
/// storageInputOutput16 refuses the pipeline with Error::Unsupported naming the feature.
#[test]
fn sixteen_bit_stage_io() {
    if no_dxc() {
        return;
    }
    let options = CompileOptions::default().enable_16bit_types();
    for device in devices() {
        if !device.capabilities().rasterizer {
            println!("skipped: {:?} has no rasterizer", device.backend());
            continue;
        }
        if !device.capabilities().shader_16bit {
            println!("skipped: {:?} has no 16-bit shader types", device.backend());
            continue;
        }
        let target = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM)).unwrap();
        let vs = shaders::hlsl_with(HALF_VARYING, "vs", "vs_6_2", options.clone());
        let ps = shaders::hlsl_with(HALF_VARYING, "ps", "ps_6_2", options.clone());
        let r = match device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() }) {
            Err(Error::Unsupported(m)) if device.backend() == BackendKind::Vulkan => {
                assert!(m.contains("storageInputOutput16"), "{m}");
                println!("skipped: {:?} has no storageInputOutput16 ({m})", device.backend());
                clean(&device);
                continue;
            }
            // naga's SPIR-V front end has no 16-bit stage IO (a known limit of wgpu).
            Err(Error::Value(m)) if device.backend() == BackendKind::Wgpu && m.contains("StorageInputOutput16") => {
                println!("skipped: {:?} ({m})", device.backend());
                continue;
            }
            r => r.unwrap_or_else(|e| panic!("{:?}: {e}", device.backend())),
        };
        r.clear([0.0, 0.0, 0.0, 0.0]).unwrap();
        r.draw(3, 1, 0, 0, &[]).unwrap();
        assert_eq!(pixel(&device, &target, 4, 4), [255, 0, 255, 255], "{:?}", device.backend());
        clean(&device);
    }
}

/// Concurrent compiles sharing one resolver: 4 threads x 4 shaders, each compiled for every
/// binary type, then run where there is a device.
#[test]
fn concurrent_compiles_share_a_resolver() {
    if no_dxc() {
        return;
    }
    let counting = Counting::new(IncludeMap::new([("lib/a.hlsl", LIB_A), ("lib/b.hlsl", LIB_B)]));
    let source = "#include \"lib/a.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A() * 100 + B() * 10 + VALUE; }
";
    let shaders: Vec<(u32, Shader)> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4u32)
            .map(|thread| {
                let counting = counting.clone();
                s.spawn(move || {
                    (0..4u32)
                        .map(|i| {
                            let value = thread * 4 + i;
                            let options = CompileOptions::default().includes(counting.clone()).define("VALUE", value.to_string());
                            let shader = shaders::hlsl_with(source, "main", "cs_6_0", options);
                            for t in binary_types() {
                                shader.compile(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
                            }
                            (230 + value, shader)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    // Every compile asked for lib/a.hlsl and lib/b.hlsl once.
    assert_eq!(counting.take(), 16 * binary_types().len() * 2);
    for device in devices() {
        for (expected, shader) in &shaders {
            assert_eq!(run(&device, shader, &[], 4)[0], *expected, "{:?}", device.backend());
        }
        clean(&device);
    }
}
