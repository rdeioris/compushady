//! The shader cache (`compushady::shaders::cache`).
//!
//! The cache is off for everything cargo runs in this checkout (`.cargo/config.toml`), so the
//! other tests always run the compilers. These tests turn it on, each on a directory of its own.
#![cfg(all(feature = "dxc", feature = "naga", not(target_arch = "wasm32")))]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use compushady::shaders::dxc::DxcOutput;
use compushady::shaders::{self, CompileOptions, IncludeDir, IncludeMap, Optimization, SpirvEnv, cache};
use compushady::*;

/// The cache is one per process: the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// A new, empty cache directory, used until dropped.
struct Fresh {
    dir: PathBuf,
    _turn: MutexGuard<'static, ()>,
}

impl Fresh {
    fn new(name: &str) -> Self {
        let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let dir = scratch(name);
        cache::set_dir(&dir);
        cache::set_max_size(cache::DEFAULT_MAX_SIZE);
        Self { dir, _turn: turn }
    }

    /// The entry files, oldest use first.
    fn entries(&self) -> Vec<PathBuf> {
        files(&self.dir.join("shaders"), "bin")
    }
}

impl Drop for Fresh {
    fn drop(&mut self) {
        cache::set_enabled(false);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("compushady-cache-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut found: Vec<_> = std::fs::read_dir(dir).map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == ext)).collect()).unwrap_or_default();
    found.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    found
}

/// `f`, with the hits and misses it caused.
fn counted<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    let before = cache::stats();
    let r = f();
    let after = cache::stats();
    (r, after.hits - before.hits, after.misses - before.misses)
}

fn no_dxc() -> bool {
    if shaders::dxc::available() {
        return false;
    }
    println!("skipped: no dxc");
    true
}

/// Writes `VALUE` (or what `value()` of an include returns) to u0.
const SHADER: &str = "RWStructuredBuffer<uint> output : register(u0);
#ifndef VALUE
#define VALUE 7
#endif
[numthreads(1, 1, 1)]
void main() { output[0] = VALUE; }
[numthreads(1, 1, 1)]
void other() { output[0] = VALUE + 1; }
";

fn spirv(source: &str, options: &CompileOptions) -> ShaderBlob {
    shaders::compile_hlsl_with(source, "main", "cs_6_0", options, ShaderBinaryType::Spirv).unwrap()
}

/// `n` shaders of the same size.
fn numbered(n: usize) -> String {
    format!("RWStructuredBuffer<uint> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() {{ output[0] = {}; }}\n", 100_000 + n)
}

#[test]
fn second_compile_is_a_hit() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("hit");
    assert_eq!(cache::dir().as_deref(), Some(fresh.dir.as_path()));
    assert!(cache::is_enabled());
    let options = CompileOptions::default();
    let (first, hits, misses) = counted(|| spirv(SHADER, &options));
    assert_eq!((hits, misses), (0, 1));
    let stats = cache::stats();
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.bytes, std::fs::metadata(&fresh.entries()[0]).unwrap().len());
    assert!(stats.bytes > first.code.len() as u64);
    let (second, hits, misses) = counted(|| spirv(SHADER, &options));
    assert_eq!((hits, misses), (1, 0));
    assert_eq!(first, second);
    assert_eq!(cache::stats().entries, 1);

    // A compile that fails is not stored: it fails again, with its diagnostics.
    let broken = "void main() { missing = 1; }";
    for _ in 0..2 {
        let (result, hits, misses) = counted(|| shaders::compile_hlsl(broken, "main", "cs_6_0", ShaderBinaryType::Spirv));
        assert!(matches!(result, Err(Error::Shader { diagnostics, .. }) if !diagnostics.is_empty()));
        assert_eq!((hits, misses), (0, 1));
    }
    assert_eq!(cache::stats().entries, 1);
}

#[test]
fn every_input_is_in_the_key() {
    if no_dxc() {
        return;
    }
    let _fresh = Fresh::new("key");
    type Compile = Box<dyn Fn() -> Result<ShaderBlob>>;
    let hlsl = |source: &'static str, entry: &'static str, profile: &'static str, options: CompileOptions, target: ShaderBinaryType| -> Compile {
        Box::new(move || shaders::compile_hlsl_with(source, entry, profile, &options, target))
    };
    let with = |options: CompileOptions| hlsl(SHADER, "main", "cs_6_0", options, ShaderBinaryType::Spirv);
    let default = CompileOptions::default;
    let edited: &'static str = Box::leak(format!("{SHADER}// edited\n").into_boxed_str());
    let mut variants: Vec<(&str, Compile)> = vec![
        ("base", with(default())),
        ("source", hlsl(edited, "main", "cs_6_0", default(), ShaderBinaryType::Spirv)),
        ("entry point", hlsl(SHADER, "other", "cs_6_0", default(), ShaderBinaryType::Spirv)),
        ("profile", hlsl(SHADER, "main", "cs_6_2", default(), ShaderBinaryType::Spirv)),
        ("define", with(default().define("VALUE", "8"))),
        ("define value", with(default().define("VALUE", "9"))),
        ("second define", with(default().define("VALUE", "8").define("UNUSED", ""))),
        ("name", with(default().name("shader.hlsl"))),
        ("hlsl version", with(default().hlsl_version(2018))),
        ("16-bit types", hlsl(SHADER, "main", "cs_6_2", default().enable_16bit_types(), ShaderBinaryType::Spirv)),
        ("O0", with(default().optimization(Optimization::O0))),
        ("O1", with(default().optimization(Optimization::O1))),
        ("debug info", with(default().debug_info())),
        ("warnings as errors", with(default().warnings_as_errors())),
        ("row major", with(default().row_major())),
        ("spirv env 1.2", with(default().spirv_env(SpirvEnv::Vulkan1_2))),
        ("spirv env 1.3", with(default().spirv_env(SpirvEnv::Vulkan1_3))),
    ];
    // The output kind: DXIL, and the SPIR-V that MSL and GLSL are made from.
    if cfg!(windows) {
        variants.push(("dxil", hlsl(SHADER, "main", "cs_6_0", default(), ShaderBinaryType::Dxil)));
    }
    variants.push(("spirv for spirv-cross", Box::new(|| shaders::dxc::compile(SHADER, "main", "cs_6_0", DxcOutput::SpirvInferredFormats, &[]).map(ShaderBlob::spirv))));
    variants.push(("extra argument", Box::new(|| shaders::dxc::compile(SHADER, "main", "cs_6_0", DxcOutput::Spirv, &["-Gis"]).map(ShaderBlob::spirv))));
    let mut blobs = Vec::new();
    for (name, compile) in &variants {
        let (blob, hits, misses) = counted(|| compile().unwrap_or_else(|e| panic!("{name}: {e}")));
        assert_eq!((hits, misses), (0, 1), "{name}: a compile the cache has not seen");
        blobs.push(blob);
    }
    assert_eq!(cache::stats().entries, variants.len() as u64);
    for ((name, compile), blob) in variants.iter().zip(&blobs) {
        let (again, hits, misses) = counted(|| compile().unwrap());
        assert_eq!((hits, misses), (1, 0), "{name}: the same compile again");
        assert_eq!(&again, blob, "{name}");
    }
    // The compilers are in every key.
    let identity = cache::identity();
    assert!(identity.contains(env!("CARGO_PKG_VERSION")) && identity.contains("naga ") && identity.contains("spirv-cross"), "{identity}");
}

const INCLUDING: &str = "#include \"lib/a.hlsl\"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A(); }
";

fn lib(b: u32) -> [(&'static str, String); 2] {
    [("lib/a.hlsl", "#include \"b.hlsl\"\nuint A() { return B() + 1; }\n".to_string()), ("lib/b.hlsl", format!("uint B() {{ return {b}; }}\n"))]
}

#[test]
fn an_edited_include_is_a_miss() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("include");
    let map = |b: u32| CompileOptions::default().includes(IncludeMap::new(lib(b)));
    let (three, hits, misses) = counted(|| spirv(INCLUDING, &map(3)));
    assert_eq!((hits, misses), (0, 1));
    // Another resolver giving the same texts.
    let (again, hits, misses) = counted(|| spirv(INCLUDING, &map(3)));
    assert_eq!((hits, misses), (1, 0));
    assert_eq!(three, again);
    // The file an include includes is edited: compiled again, and the output follows.
    let (four, hits, misses) = counted(|| spirv(INCLUDING, &map(4)));
    assert_eq!((hits, misses), (0, 1));
    assert_ne!(three.code, four.code);
    let (again, hits, misses) = counted(|| spirv(INCLUDING, &map(4)));
    assert_eq!((hits, misses), (1, 0));
    assert_eq!(four, again);
    // One entry per source and options: the edit replaced it.
    assert_eq!(cache::stats().entries, 1);
    let (back, hits, misses) = counted(|| spirv(INCLUDING, &map(3)));
    assert_eq!((hits, misses), (0, 1));
    assert_eq!(three, back);

    // Files on disk.
    let root = fresh.dir.join("include-root");
    std::fs::create_dir_all(root.join("lib")).unwrap();
    let write = |b: u32| lib(b).iter().for_each(|(path, text)| std::fs::write(root.join(path), text).unwrap());
    let dir = CompileOptions::default().includes(IncludeDir::new(&root)).define("ON_DISK", "1");
    write(5);
    let (five, hits, misses) = counted(|| spirv(INCLUDING, &dir));
    assert_eq!((hits, misses), (0, 1));
    assert_eq!(counted(|| spirv(INCLUDING, &dir)), (five.clone(), 1, 0));
    write(6);
    let (six, hits, misses) = counted(|| spirv(INCLUDING, &dir));
    assert_eq!((hits, misses), (0, 1));
    assert_ne!(five.code, six.code);
    assert_eq!(counted(|| spirv(INCLUDING, &dir)), (six, 1, 0));
    // The file is gone: the entry is not used, and the compile fails as it would without a cache.
    std::fs::remove_file(root.join("lib").join("b.hlsl")).unwrap();
    let (gone, hits, misses) = counted(|| shaders::compile_hlsl_with(INCLUDING, "main", "cs_6_0", &dir, ShaderBinaryType::Spirv));
    assert!(matches!(gone, Err(Error::Shader { .. })), "{gone:?}");
    assert_eq!((hits, misses), (0, 1));
    // So is a compile without a resolver.
    let (none, hits, misses) = counted(|| shaders::compile_hlsl_with(INCLUDING, "main", "cs_6_0", &CompileOptions::default().define("ON_DISK", "1"), ShaderBinaryType::Spirv));
    assert!(matches!(none, Err(Error::Shader { .. })), "{none:?}");
    assert_eq!((hits, misses), (0, 1));
}

/// A file that was not there when the entry was made, and would now be found first.
#[test]
fn an_include_that_appears_is_a_miss() {
    if no_dxc() {
        return;
    }
    let _fresh = Fresh::new("appears");
    let source = "#include \"x.hlsl\"\nRWStructuredBuffer<uint> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0] = X(); }\n";
    let compile = |files: &[(&str, &str)]| {
        let options = CompileOptions::default().includes(IncludeMap::new(files.iter().copied())).name("src/main.hlsl");
        shaders::dxc::compile_with_options(source, "main", "cs_6_0", DxcOutput::Spirv, &["-I", "inc"], &options).unwrap()
    };
    // DXC asks for src/x.hlsl first, then inc/x.hlsl.
    let in_inc = [("inc/x.hlsl", "uint X() { return 1; }\n")];
    let (first, hits, misses) = counted(|| compile(&in_inc));
    assert_eq!((hits, misses), (0, 1));
    assert_eq!(counted(|| compile(&in_inc)), (first.clone(), 1, 0));
    let both = [("inc/x.hlsl", "uint X() { return 1; }\n"), ("src/x.hlsl", "uint X() { return 2; }\n")];
    let (second, hits, misses) = counted(|| compile(&both));
    assert_eq!((hits, misses), (0, 1));
    assert_ne!(first, second);
    assert_eq!(counted(|| compile(&both)), (second, 1, 0));
}

#[test]
fn damaged_entries_are_misses() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("damaged");
    let options = CompileOptions::default();
    let good = spirv(SHADER, &options);
    let entry = fresh.entries().pop().unwrap();
    let whole = std::fs::read(&entry).unwrap();
    let flipped = |at: usize| {
        let mut data = whole.clone();
        data[at] ^= 0x40;
        data
    };
    let damages: Vec<(&str, Vec<u8>)> = vec![
        ("truncated to half", whole[..whole.len() / 2].to_vec()),
        ("truncated by a byte", whole[..whole.len() - 1].to_vec()),
        ("only the magic", whole[..8].to_vec()),
        ("empty", Vec::new()),
        ("a flipped byte in the magic", flipped(0)),
        ("a flipped byte in the checksum", flipped(10)),
        ("a flipped byte in the middle", flipped(whole.len() / 2)),
        ("a flipped last byte", flipped(whole.len() - 1)),
        ("a byte appended", [whole.as_slice(), &[0]].concat()),
        ("something else", b"not a cache entry".to_vec()),
    ];
    for (name, data) in damages {
        std::fs::write(&entry, data).unwrap();
        let (blob, hits, misses) = counted(|| spirv(SHADER, &options));
        assert_eq!((hits, misses), (0, 1), "{name}");
        assert_eq!(blob, good, "{name}");
        // The compile wrote the entry again.
        assert_eq!(std::fs::read(&entry).unwrap(), whole, "{name}");
        assert_eq!(counted(|| spirv(SHADER, &options)), (good.clone(), 1, 0), "{name}");
    }
    // An entry that cannot be read (a directory in its place) or replaced.
    std::fs::remove_file(&entry).unwrap();
    std::fs::create_dir(&entry).unwrap();
    for _ in 0..2 {
        assert_eq!(counted(|| spirv(SHADER, &options)), (good.clone(), 0, 1));
    }
    std::fs::remove_dir(&entry).unwrap();
    assert!(files(&fresh.dir.join("shaders"), "tmp").is_empty());
    // A cache directory that cannot be made (a file is in the way): compiles go on.
    let blocked = fresh.dir.join("blocked");
    std::fs::write(&blocked, b"").unwrap();
    cache::set_dir(blocked.join("cache"));
    for _ in 0..2 {
        assert_eq!(counted(|| spirv(SHADER, &options)), (good.clone(), 0, 1));
    }
    assert_eq!(cache::stats().entries, 0);
    cache::set_dir(&fresh.dir);
}

#[test]
fn least_recently_used_entries_are_evicted() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("evict");
    let options = CompileOptions::default();
    // The file times order the entries: keep them apart.
    let compile = |n: usize| {
        std::thread::sleep(Duration::from_millis(30));
        counted(|| spirv(&numbered(n), &options))
    };
    for n in 0..4 {
        assert_eq!(compile(n).2, 1);
    }
    let size = cache::stats().bytes / 4;
    assert_eq!(cache::stats().entries, 4);
    // Room for four entries and a half.
    let max = size * 4 + size / 2;
    cache::set_max_size(max);
    assert_eq!(cache::max_size(), max);
    // Using the oldest makes it the newest.
    assert_eq!(compile(0).1, 1);
    // The fifth entry is one too many: the least recently used go (1 and 2), until an eighth
    // of the cap is free.
    assert_eq!(compile(4).2, 1);
    let stats = cache::stats();
    assert!(stats.bytes <= max - max / 8, "{stats:?}, cap {max}");
    assert_eq!(stats.entries, 3);
    assert_eq!(fresh.entries().len(), 3);
    for n in [0, 3, 4] {
        assert_eq!(compile(n).1, 1, "shader {n} was evicted");
    }
    for n in [1, 2] {
        assert_eq!(compile(n).2, 1, "shader {n} was kept");
    }
    assert!(cache::stats().bytes <= max);
    // Counted again by a cache that starts on a directory already over its cap.
    cache::set_max_size(size * 2 + size / 2);
    assert_eq!(compile(5).2, 1);
    let stats = cache::stats();
    assert!(stats.entries <= 2 && stats.bytes <= size * 2 + size / 2, "{stats:?}");
    assert_eq!(compile(5).1, 1);
    // An entry bigger than the cap is not stored.
    cache::set_max_size(16);
    assert_eq!(compile(6).2, 1);
    assert_eq!(compile(6).2, 1);
}

#[test]
fn disabled_cache_stores_nothing() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("disabled");
    let options = CompileOptions::default();
    cache::set_enabled(false);
    assert!(!cache::is_enabled());
    assert_eq!(cache::dir(), None);
    let before = cache::stats();
    let off = spirv(SHADER, &options);
    spirv(SHADER, &options);
    assert_eq!(cache::stats(), CacheStats { entries: 0, bytes: 0, ..before });
    assert!(!fresh.dir.exists());
    cache::clear().unwrap();
    // On again: the directory set before is back, and what the cache gives is what DXC gave.
    cache::set_enabled(true);
    assert_eq!(cache::dir().as_deref(), Some(fresh.dir.as_path()));
    assert_eq!(counted(|| spirv(SHADER, &options)), (off.clone(), 0, 1));
    assert_eq!(counted(|| spirv(SHADER, &options)), (off, 1, 0));
}

use compushady::shaders::cache::CacheStats;

#[test]
fn clear_deletes_the_entries() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("clear");
    let options = CompileOptions::default();
    spirv(&numbered(0), &options);
    spirv(&numbered(1), &options);
    assert_eq!(cache::stats().entries, 2);
    // A writer's leftover goes too; other files in the directory are not the cache's.
    let shaders = fresh.dir.join("shaders");
    std::fs::write(shaders.join("left.123-0.tmp"), b"x").unwrap();
    std::fs::write(shaders.join("notes.txt"), b"x").unwrap();
    cache::clear().unwrap();
    let stats = cache::stats();
    assert_eq!((stats.entries, stats.bytes), (0, 0));
    assert_eq!(std::fs::read_dir(&shaders).unwrap().count(), 1);
    assert_eq!(counted(|| spirv(&numbered(0), &options)).2, 1);
    assert_eq!(cache::stats().entries, 1);
}

const WGSL: &str = "@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(1) fn main() { output[0] = 7u; }
@compute @workgroup_size(1) fn other() { output[0] = 8u; }
";
const GLSL: &str = "#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Output { uint values[]; } o;
void main() { o.values[0] = 7u; }
";

#[test]
fn naga_and_spirv_cross_compiles_are_cached() {
    let _fresh = Fresh::new("naga");
    let (spirv, hits, misses) = counted(|| shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Spirv).unwrap());
    assert_eq!((hits, misses), (0, 1));
    assert_eq!(counted(|| shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Spirv).unwrap()), (spirv.clone(), 1, 0));
    assert_eq!(spirv.entry_point.as_deref(), Some("main"));
    assert_eq!(spirv.workgroup_size, [1, 1, 1]);
    // The entry point and the source are in the key.
    let (other, hits, misses) = counted(|| shaders::compile_wgsl(WGSL, "other", ShaderBinaryType::Spirv).unwrap());
    assert_eq!((hits, misses), (0, 1));
    assert_ne!(spirv, other);
    assert_eq!(counted(|| shaders::compile_wgsl(&format!("{WGSL}// edited\n"), "main", ShaderBinaryType::Spirv).unwrap()).2, 1);
    // GLSL with the same text as nothing else.
    let (glsl, hits, misses) = counted(|| shaders::compile_glsl(GLSL, "main", ShaderBinaryType::Spirv).unwrap());
    assert_eq!((hits, misses), (0, 1));
    assert_eq!(counted(|| shaders::compile_glsl(GLSL, "main", ShaderBinaryType::Spirv).unwrap()), (glsl, 1, 0));
    // A failing compile is not stored.
    for _ in 0..2 {
        let (broken, hits, misses) = counted(|| shaders::compile_wgsl("fn main( {", "main", ShaderBinaryType::Spirv));
        assert!(matches!(broken, Err(Error::Shader { .. })));
        assert_eq!((hits, misses), (0, 1));
    }

    #[cfg(feature = "spirv-cross")]
    {
        // The target is in the key; MSL also looks its SPIR-V up in SPIRV-Cross's entries.
        let (msl, hits, misses) = counted(|| shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Msl).unwrap());
        assert_eq!((hits, misses), (0, 2));
        assert_eq!(counted(|| shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Msl).unwrap()), (msl.clone(), 1, 0));
        assert!(String::from_utf8(msl.code).unwrap().contains("kernel"));
        // The conversions on their own.
        let (direct, hits, misses) = counted(|| shaders::spirv_cross_compile::to_msl(&other.code).unwrap());
        assert_eq!((hits, misses), (0, 1));
        assert_eq!(counted(|| shaders::spirv_cross_compile::to_msl(&other.code).unwrap()), (direct, 1, 0));
        assert_eq!(counted(|| shaders::spirv_cross_compile::to_msl_with(&other.code, true).unwrap()).2, 1);
        let (glsl, hits, misses) = counted(|| shaders::spirv_cross_compile::to_glsl(&other.code).unwrap());
        assert_eq!((hits, misses), (0, 1));
        assert_eq!(counted(|| shaders::spirv_cross_compile::to_glsl(&other.code).unwrap()), (glsl, 1, 0));
        // Not SPIR-V: an error both times.
        for _ in 0..2 {
            assert!(shaders::spirv_cross_compile::to_msl(&[1, 2, 3, 4]).is_err());
        }
    }
    if cfg!(windows) && shaders::dxc::available() {
        // DXIL is naga's HLSL through DXC: both compiles are looked up, one hit answers.
        let (dxil, hits, misses) = counted(|| shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Dxil).unwrap());
        assert_eq!((hits, misses), (0, 2));
        assert_eq!(counted(|| shaders::compile_wgsl(WGSL, "main", ShaderBinaryType::Dxil).unwrap()), (dxil, 1, 0));
    }
}

/// What the cache hands out runs, on every backend, and a pipeline made again compiles nothing.
#[test]
fn cached_shaders_run() {
    if no_dxc() {
        return;
    }
    let _fresh = Fresh::new("run");
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    for device in BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()) {
        let run = |shader: &Shader| {
            let out = device.create_buffer(BufferDesc { size: 16, stride: 4, ..Default::default() }).unwrap();
            let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
            let compute = device.create_compute(shader, ComputeDesc { uav: &[&out], ..Default::default() }).unwrap_or_else(|e| panic!("{:?}: {e}", device.backend()));
            compute.dispatch(1, 1, 1, &[]).unwrap();
            out.copy_to(&rb, &CopyRegion::default()).unwrap();
            u32::from_le_bytes(rb.readback(0, 0).unwrap()[..4].try_into().unwrap())
        };
        let value = 20 + device.backend() as u32;
        let hlsl = || shaders::hlsl_with(SHADER, "main", "cs_6_0", CompileOptions::default().define("VALUE", value.to_string()));
        for (name, shader, expected) in [("hlsl", &hlsl as &dyn Fn() -> Shader, value), ("wgsl", &|| shaders::wgsl(WGSL, "main"), 7)] {
            assert_eq!(run(&shader()), expected, "{:?} {name}", device.backend());
            let (again, hits, misses) = counted(|| run(&shader()));
            assert_eq!(again, expected, "{:?} {name} from the cache", device.backend());
            assert!(hits > 0 || name == "wgsl", "{:?} {name}: {hits} hits", device.backend());
            assert_eq!(misses, 0, "{:?} {name}: compiled again", device.backend());
        }
    }
}

// ---------------------------------------------------------------- other processes

/// This test binary again, running the (ignored) test `name` with `envs`.
fn child(name: &str, envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args([name, "--exact", "--ignored", "--nocapture", "--test-threads=1"]).env("COMPUSHADY_CACHE_TEST_CHILD", "1");
    for var in ["COMPUSHADY_CACHE", "COMPUSHADY_CACHE_DIR", "COMPUSHADY_CACHE_MAX_MB"] {
        command.env_remove(var);
    }
    command.envs(envs.iter().copied()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command
}

/// The child's output, once it has passed.
fn passed(output: std::process::Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success() && stdout.contains("1 passed"), "child failed:\n{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
    stdout
}

fn is_child() -> bool {
    std::env::var_os("COMPUSHADY_CACHE_TEST_CHILD").is_some()
}

#[test]
fn environment_switches() {
    if no_dxc() {
        return;
    }
    let dir = scratch("env");
    let dir_str = dir.to_str().unwrap();
    // COMPUSHADY_CACHE=0: nothing is read or written, wherever the directory is.
    passed(child("child_cache_is_off", &[("COMPUSHADY_CACHE", "0"), ("COMPUSHADY_CACHE_DIR", dir_str)]).output().unwrap());
    assert!(!dir.exists());
    // COMPUSHADY_CACHE_DIR: the first process misses, the next one hits what it stored.
    for expected in ["miss", "hit"] {
        passed(child("child_cache_is_on", &[("COMPUSHADY_CACHE_DIR", dir_str), ("COMPUSHADY_CACHE_MAX_MB", "3"), ("EXPECTED", expected)]).output().unwrap());
        assert_eq!(files(&dir.join("shaders"), "bin").len(), 1);
    }
    // Without it, the platform's cache directory.
    let home = scratch("home");
    let home_str = home.to_str().unwrap();
    passed(child("child_default_directory", &[("LOCALAPPDATA", home_str), ("XDG_CACHE_HOME", home_str), ("HOME", home_str)]).output().unwrap());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
#[ignore = "run by environment_switches"]
fn child_cache_is_off() {
    if !is_child() {
        return;
    }
    assert!(!cache::is_enabled());
    assert_eq!(cache::dir(), None);
    spirv(SHADER, &CompileOptions::default());
    spirv(SHADER, &CompileOptions::default());
    assert_eq!(cache::stats(), CacheStats::default());
}

#[test]
#[ignore = "run by environment_switches"]
fn child_cache_is_on() {
    if !is_child() {
        return;
    }
    assert_eq!(cache::dir(), std::env::var_os("COMPUSHADY_CACHE_DIR").map(PathBuf::from));
    assert_eq!(cache::max_size(), 3 << 20);
    let (_, hits, misses) = counted(|| spirv(SHADER, &CompileOptions::default()));
    let expected = if std::env::var("EXPECTED").unwrap() == "hit" { (1, 0) } else { (0, 1) };
    assert_eq!((hits, misses), expected);
    assert_eq!(cache::stats().entries, 1);
}

#[test]
#[ignore = "run by environment_switches"]
fn child_default_directory() {
    if !is_child() {
        return;
    }
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let expected = if cfg!(windows) {
        home.join("compushady").join("cache")
    } else if cfg!(target_vendor = "apple") {
        home.join("Library").join("Caches").join("compushady")
    } else {
        home.join("compushady")
    };
    assert_eq!(cache::dir(), Some(expected));
    assert_eq!(cache::max_size(), cache::DEFAULT_MAX_SIZE);
}

const WRITERS: usize = 6;
const SHARED: usize = 8;

/// The blobs of the `SHARED` shaders, as one line of text.
fn shared_digest() -> String {
    (0..SHARED).map(|n| spirv(&numbered(n), &CompileOptions::default()).code.iter().map(|b| format!("{b:02x}")).collect::<String>()).collect::<Vec<_>>().join(".")
}

/// Several processes compile the same shaders at the same moment, into one directory.
#[test]
fn processes_share_a_directory() {
    if no_dxc() {
        return;
    }
    let fresh = Fresh::new("shared");
    let dir = fresh.dir.to_str().unwrap();
    let go = fresh.dir.join("go");
    std::fs::create_dir_all(&fresh.dir).unwrap();
    let children: Vec<_> = (0..WRITERS).map(|_| child("child_writes_shared_entries", &[("COMPUSHADY_CACHE_DIR", dir), ("GO", go.to_str().unwrap())]).spawn().unwrap()).collect();
    // Every child has loaded DXC by now and waits for this file.
    std::thread::sleep(Duration::from_millis(1500));
    std::fs::write(&go, b"").unwrap();
    cache::set_enabled(false);
    let expected = shared_digest();
    cache::set_enabled(true);
    for child in children {
        let stdout = passed(child.wait_with_output().unwrap());
        let digests: Vec<&str> = stdout.lines().filter_map(|l| l.strip_prefix("digest ")).collect();
        assert_eq!(digests.len(), 4, "{stdout}");
        assert!(digests.iter().all(|d| *d == expected), "a child read something DXC did not write");
    }
    // One entry per shader, no temporary file left, and they are what DXC writes.
    assert_eq!(fresh.entries().len(), SHARED);
    assert!(files(&fresh.dir.join("shaders"), "tmp").is_empty());
    let (digest, hits, misses) = counted(shared_digest);
    assert_eq!((hits, misses), (SHARED as u64, 0));
    assert_eq!(digest, expected);
}

#[test]
#[ignore = "run by processes_share_a_directory"]
fn child_writes_shared_entries() {
    if !is_child() {
        return;
    }
    assert!(shaders::dxc::available());
    let go = PathBuf::from(std::env::var_os("GO").unwrap());
    while !go.exists() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // Twice with what the others are writing, twice more after clearing it under them.
    for round in 0..4 {
        if round == 2 {
            let _ = cache::clear();
        }
        // libtest writes "test <name> ... " before the first line.
        println!("
digest {}", shared_digest());
    }
}
