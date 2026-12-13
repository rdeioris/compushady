//! Options of HLSL compiles (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §3.1).
// Without DXC (the wasm build) the DXC-facing helpers (`dxc_name`, `is_default`, ...) are unused.
#![cfg_attr(not(feature = "dxc"), allow(dead_code))]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::diagnostics::normalize_include_path;

/// How naga compiles a WGSL shader ([`super::wgsl_with`]). The default is compushady's compile
/// without options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WgslOptions {
    /// naga's loop guard (`force_loop_bounding`): every loop gets a counter and an exit test, so
    /// a loop that never ends stops instead of hanging the GPU. On by default, as in naga and
    /// wgpu. Turn it off only for a shader whose every loop ends on its own: on a Mali-G57 the
    /// guard cost a large wireframe's line pass about 40% of its vertex and fragment time.
    /// Applies to the SPIR-V, DXIL, MSL and GLSL compushady compiles; the wgpu backend builds
    /// its modules with wgpu's own checks.
    pub loop_bounding: bool,
}

impl Default for WgslOptions {
    fn default() -> Self {
        Self { loop_bounding: true }
    }
}

/// How DXC compiles an HLSL shader. The default reproduces compushady's compile without options:
/// DXC gets no extra argument.
#[derive(Clone, Default)]
pub struct CompileOptions {
    /// `-D NAME=VALUE`; an empty value is `-D NAME`.
    pub defines: Vec<(String, String)>,
    /// Resolves `#include`; `None` makes any `#include` a compile error, as before.
    pub includes: Option<Arc<dyn IncludeResolver>>,
    /// The main source's file name in diagnostics and `__FILE__`; includes resolve relative to
    /// its directory. `None`: diagnostics say "<source>" (and DXC gets no name, as before, so
    /// `__FILE__` is DXC's "hlsl.hlsl"; user ruling 2026-11-29). For `IncludeDir`, use a
    /// relative name: an absolute one makes DXC ask for absolute include paths, which
    /// `IncludeDir` refuses.
    pub name: Option<String>,
    /// `-HV`; 0 = DXC's default (2021).
    pub hlsl_version: u32,
    /// `-enable-16bit-types` (shader model 6.2+); see `Capabilities::shader_16bit`.
    pub enable_16bit_types: bool,
    /// `-O0`..`-O3`; default O3 (DXC's default).
    pub optimization: Optimization,
    /// DXIL: `-Zi -Qembed_debug`; SPIR-V: `-Zi`, plus `-fspv-debug=vulkan-with-source` when the
    /// SPIR-V target is Vulkan 1.2 or later. MSL and GLSL output carry none. The extended SPIR-V
    /// debug info uses SPV_KHR_non_semantic_info: the Vulkan backend enables
    /// VK_KHR_shader_non_semantic_info wherever the device has it; on a device without it,
    /// validation layers flag such pipelines. The wgpu backend can't use SPIR-V with debug info
    /// (naga's SPIR-V front end refuses its `OpLine`s): pipelines from such shaders fail there.
    pub debug_info: bool,
    /// `-WX`.
    pub warnings_as_errors: bool,
    /// `-Zpr` (row-major matrices by default; DXC's default is column-major).
    pub row_major: bool,
    /// `-fspv-target-env`, for SPIR-V and for what is made from it (MSL, GLSL, the Metal ray
    /// tracing emulation); ignored for DXIL. `None` keeps compushady's choice: DXC's default, or
    /// Vulkan 1.2 for ray queries, ray tracing libraries and mesh shaders.
    ///
    /// To make that choice, compushady also scans the includes DXC loaded: when one mentions
    /// `RayQuery` or `RaytracingAccelerationStructure` and the main source doesn't, the shader is
    /// compiled a second time for Vulkan 1.2 (so a shared header declaring the scene's TLAS
    /// doubles the compile time of every shader including it). An explicit target, such as
    /// `spirv_env(SpirvEnv::Vulkan1_2)`, skips the scan and the second compile.
    pub spirv_env: Option<SpirvEnv>,
}

impl std::fmt::Debug for CompileOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompileOptions")
            .field("defines", &self.defines)
            .field("includes", &self.includes.as_ref().map(|_| "<resolver>"))
            .field("name", &self.name)
            .field("hlsl_version", &self.hlsl_version)
            .field("enable_16bit_types", &self.enable_16bit_types)
            .field("optimization", &self.optimization)
            .field("debug_info", &self.debug_info)
            .field("warnings_as_errors", &self.warnings_as_errors)
            .field("row_major", &self.row_major)
            .field("spirv_env", &self.spirv_env)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Optimization {
    O0,
    O1,
    O2,
    #[default]
    O3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpirvEnv {
    Vulkan1_1,
    Vulkan1_2,
    Vulkan1_3,
}

impl SpirvEnv {
    pub(crate) fn dxc_name(self) -> &'static str {
        match self {
            Self::Vulkan1_1 => "vulkan1.1",
            Self::Vulkan1_2 => "vulkan1.2",
            Self::Vulkan1_3 => "vulkan1.3",
        }
    }

    /// The target of a `-fspv-target-env=` value, `None` for one compushady doesn't know.
    pub(crate) fn from_dxc_name(name: &str) -> Option<Self> {
        [Self::Vulkan1_1, Self::Vulkan1_2, Self::Vulkan1_3].into_iter().find(|e| e.dxc_name() == name)
    }

    /// DXC needs Vulkan 1.2 for `-fspv-debug=vulkan-with-source` (spec §4).
    pub(crate) fn has_extended_debug_info(self) -> bool {
        !matches!(self, Self::Vulkan1_1)
    }
}

/// Resolves `#include`s.
///
/// Called from DXC's include handler, possibly from several compiles on several threads at
/// once. `None` is reported by DXC as a file it cannot open; a resolver that finds a file it
/// cannot hand over (text that isn't valid UTF-8, say) can return an `#error` line saying why
/// instead, as [`IncludeDir`] does, so the diagnostic names the real problem.
pub trait IncludeResolver: Send + Sync {
    /// The text of the file at `path`, or `None` if there is none. `path` is the name in the
    /// `#include`, joined to the including file's directory by DXC and normalised by compushady
    /// (forward slashes, no `./`, `..` collapsed); it is also the file name diagnostics use.
    fn resolve(&self, path: &str) -> Option<String>;
}

impl<T: IncludeResolver + ?Sized> IncludeResolver for Arc<T> {
    fn resolve(&self, path: &str) -> Option<String> {
        (**self).resolve(path)
    }
}

impl CompileOptions {
    pub fn define(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.defines.push((name.into(), value.into()));
        self
    }
    pub fn includes(mut self, resolver: impl IncludeResolver + 'static) -> Self {
        self.includes = Some(Arc::new(resolver));
        self
    }
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    pub fn hlsl_version(mut self, version: u32) -> Self {
        self.hlsl_version = version;
        self
    }
    pub fn enable_16bit_types(mut self) -> Self {
        self.enable_16bit_types = true;
        self
    }
    pub fn optimization(mut self, level: Optimization) -> Self {
        self.optimization = level;
        self
    }
    pub fn debug_info(mut self) -> Self {
        self.debug_info = true;
        self
    }
    pub fn warnings_as_errors(mut self) -> Self {
        self.warnings_as_errors = true;
        self
    }
    pub fn row_major(mut self) -> Self {
        self.row_major = true;
        self
    }
    pub fn spirv_env(mut self, env: SpirvEnv) -> Self {
        self.spirv_env = Some(env);
        self
    }

    /// Every field at its default: the compile is exactly the one without options.
    // Only the ray tracing library blobs for Metal (dxc + spirv-cross) ask.
    #[cfg_attr(not(feature = "spirv-cross"), allow(dead_code))]
    pub(crate) fn is_default(&self) -> bool {
        self.defines.is_empty()
            && self.includes.is_none()
            && self.name.is_none()
            && self.hlsl_version == 0
            && !self.enable_16bit_types
            && self.optimization == Optimization::O3
            && !self.debug_info
            && !self.warnings_as_errors
            && !self.row_major
            && self.spirv_env.is_none()
    }
}

/// Files under a directory on disk. A path that would leave the directory (`..` past the root,
/// an absolute path or a drive) resolves to `None`.
///
/// The check works on the path's text only: a symlink inside the directory is followed wherever
/// it points, and Windows device names (`CON`, `NUL`, `COM1`, ...) are not refused.
///
/// A file that exists but isn't valid UTF-8 resolves to a one-line `#error` saying so, so the
/// compile fails with that message at the include rather than with "file not found".
#[derive(Debug, Clone)]
pub struct IncludeDir {
    root: PathBuf,
}

impl IncludeDir {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

impl IncludeResolver for IncludeDir {
    fn resolve(&self, path: &str) -> Option<String> {
        let path = normalize_include_path(path);
        if path.is_empty() || path.starts_with('/') || path.split('/').any(|p| p == ".." || p.contains(':')) {
            return None;
        }
        let bytes = std::fs::read(self.root.join(&path)).ok()?;
        Some(String::from_utf8(bytes).unwrap_or_else(|_| format!("#error \"{} is not valid UTF-8\"\n", path.replace('"', "'"))))
    }
}

/// Files in memory, typically from `include_str!`. Paths are normalized like the ones DXC asks for.
#[derive(Debug, Clone, Default)]
pub struct IncludeMap {
    files: HashMap<String, String>,
}

impl IncludeMap {
    pub fn new<I: IntoIterator<Item = (S, T)>, S: Into<String>, T: Into<String>>(files: I) -> Self {
        Self { files: files.into_iter().map(|(path, text)| (normalize_include_path(&path.into()), text.into())).collect() }
    }
}

impl IncludeResolver for IncludeMap {
    fn resolve(&self, path: &str) -> Option<String> {
        self.files.get(&normalize_include_path(path)).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn include_map_normalizes_both_sides() {
        let map = IncludeMap::new([("./lib\\a.hlsl", "A"), ("b.hlsl", "B")]);
        assert_eq!(map.resolve("lib/a.hlsl").as_deref(), Some("A"));
        assert_eq!(map.resolve(".\\lib/./x/../a.hlsl").as_deref(), Some("A"));
        assert_eq!(map.resolve("b.hlsl").as_deref(), Some("B"));
        assert_eq!(map.resolve("c.hlsl"), None);
    }

    #[test]
    fn include_dir_stays_inside_its_root() {
        let base = std::env::temp_dir().join(format!("compushady-includedir-unit-{}", std::process::id()));
        let root = base.join("root");
        std::fs::create_dir_all(root.join("lib")).unwrap();
        std::fs::write(root.join("lib").join("a.hlsl"), "A").unwrap();
        std::fs::write(base.join("outside.hlsl"), "OUT").unwrap();
        let dir = IncludeDir::new(&root);
        assert_eq!(dir.resolve("./lib/a.hlsl").as_deref(), Some("A"));
        assert_eq!(dir.resolve("lib/../lib/a.hlsl").as_deref(), Some("A"));
        assert_eq!(dir.resolve("../outside.hlsl"), None);
        assert_eq!(dir.resolve("lib/../../outside.hlsl"), None);
        let absolute = base.join("outside.hlsl").to_string_lossy().into_owned();
        assert_eq!(dir.resolve(&absolute), None);
        assert_eq!(dir.resolve("lib/missing.hlsl"), None);
        std::fs::write(root.join("lib").join("latin1.hlsl"), b"// caf\xe9\n").unwrap();
        assert_eq!(dir.resolve("lib/latin1.hlsl").as_deref(), Some("#error \"lib/latin1.hlsl is not valid UTF-8\"\n"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
