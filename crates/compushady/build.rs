//! With the `dxc-download` feature (a default one): fetch the DirectX Shader Compiler for the
//! target platform, so HLSL works with no setup. Without it, this script does nothing.
//!
//! DXC is too big for crates.io (each platform is 10-18 MB compressed), so it comes from the
//! compushady GitHub release `dxc-<release>`: Microsoft's official libraries for Windows, and
//! builds of the same tag for Linux x86_64 and aarch64 (manylinux_2_28: glibc 2.28+) and macOS (universal, 11+),
//! which Microsoft does not publish. Archives are checked against the SHA-256 digests below.
//!
//! The libraries land in `<target>/<profile>/.compushady-dxc/<release>/<platform>/`, whose path
//! is compiled in (`COMPUSHADY_DXC_BUILD_DIR`), and are also copied next to the binaries in
//! `<target>/<profile>/`, to ship with them. Downloads are skipped on docs.rs, when offline
//! (`CARGO_NET_OFFLINE`) or with `COMPUSHADY_DXC_DOWNLOAD=0`: the build continues, and DXC is
//! then searched at run time as usual (`COMPUSHADY_DXC_PATH`, next to the executable, ...).
//! `curl` and `tar` must be available (they ship with Windows 10+, macOS and Linux).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    cache_identity();
    #[cfg(feature = "dxc-download")]
    dxc::download();
}

/// What the shader cache's keys hold about this build (`shaders::cache::identity`), so entries
/// written by another build are never taken for this one's:
/// `COMPUSHADY_SHADERS_FINGERPRINT`, a hash of `src/shaders` (the compiler arguments, the
/// binding remaps and everything else the output depends on live there), and
/// `COMPUSHADY_COMPILERS`, the versions of the compiler crates as the `Cargo.lock` of this
/// build resolved them (found above the target directory, or above this crate when the target
/// directory is outside the workspace, as with `CARGO_TARGET_DIR`; "unknown" when there is none).
fn cache_identity() {
    println!("cargo:rerun-if-changed=src/shaders");
    let mut files: Vec<_> = std::fs::read_dir("src/shaders").map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    files.sort();
    // FNV-1a; line endings left out, so a checkout with CRLF has the same fingerprint.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut add = |bytes: &[u8]| {
        for b in bytes.iter().filter(|b| **b != b'\r') {
            hash = (hash ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for file in &files {
        add(file.file_name().unwrap_or_default().to_string_lossy().as_bytes());
        add(&std::fs::read(file).unwrap_or_default());
    }
    println!("cargo:rustc-env=COMPUSHADY_SHADERS_FINGERPRINT={hash:016x}");

    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    let mut versions = Vec::new();
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    if let Some(lock) = out.ancestors().chain(manifest.ancestors()).map(|d| d.join("Cargo.lock")).find(|p| p.is_file()) {
        println!("cargo:rerun-if-changed={}", lock.display());
        let text = std::fs::read_to_string(&lock).unwrap_or_default();
        let value = |line: &str, key: &str| line.strip_prefix(key).map(|v| v.trim().trim_matches('"').to_string());
        let mut name = String::new();
        for line in text.lines() {
            if let Some(n) = value(line, "name = ") {
                name = n;
            } else if let Some(version) = value(line, "version = ") {
                if ["naga", "spirv-cross2", "spirv-cross-sys"].contains(&name.as_str()) {
                    versions.push(format!("{name} {version}"));
                }
            }
        }
    }
    println!("cargo:rustc-env=COMPUSHADY_COMPILERS={}", if versions.is_empty() { "unknown".to_string() } else { versions.join(", ") });
}

#[cfg(feature = "dxc-download")]
mod dxc {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use sha2::{Digest, Sha256};

    const VERSION: &str = "v1.9.2609";
    /// The GitHub release (`dxc-<RELEASE>`) and the folder the libraries land in: a rebuild of
    /// the same DXC version gets a new one, so builds that kept the old files fetch again
    /// (-1: linux-x64 built with Clang, the GCC 14 build miscompiled DXC).
    const RELEASE: &str = "v1.9.2609-1";
    const BASE: &str = "https://github.com/rdeioris/compushady/releases/download/dxc-";
    /// platform -> (SHA-256 of `dxc-<version>-<platform>.tar.gz`, libraries in it)
    const ARCHIVES: &[(&str, &str, &[&str])] = &[
        ("windows-x64", "5103b5cb44c55ab1209398c192ac230c58e3f60f60cd62c6eabdafa292786a7b", &["dxcompiler.dll", "dxil.dll"]),
        ("windows-arm64", "a707f032ef0b8aa850b59db5e884f9cb83730472d209170cc693877bc485858f", &["dxcompiler.dll", "dxil.dll"]),
        ("linux-x64", "c8c4a475f00cca6db17715f1b5666e6a6e818aac8c2019b1ae6b4866c710e655", &["libdxcompiler.so"]),
        ("linux-arm64", "a719aef3d1f06f0a082e66cc6c9b8b5f5695afa5432b002ec719f9b2a5a3edc4", &["libdxcompiler.so"]),
        ("macos-universal", "e0967c3f7155599a482c7eb2771e57427e12c96f3b9867275951b6b4826650a4", &["libdxcompiler.dylib"]),
    ];

    fn warn(message: &str) {
        println!("cargo:warning=compushady dxc-download: {message}");
    }

    fn platform() -> Option<&'static str> {
        let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        match (os.as_str(), arch.as_str()) {
            ("windows", "x86_64") => Some("windows-x64"),
            ("windows", "aarch64") => Some("windows-arm64"),
            ("linux", "x86_64") => Some("linux-x64"),
            ("linux", "aarch64") => Some("linux-arm64"),
            ("macos", _) => Some("macos-universal"),
            _ => None,
        }
    }

    /// `<target>/<profile>` (or `<target>/<triple>/<profile>`): OUT_DIR is `<that>/build/<pkg>/out`.
    fn profile_dir() -> PathBuf {
        let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        out.ancestors().nth(3).unwrap().to_path_buf()
    }

    fn sha256(path: &Path) -> std::io::Result<String> {
        let data = std::fs::read(path)?;
        Ok(Sha256::digest(&data).iter().map(|b| format!("{b:02x}")).collect())
    }

    fn run(command: &mut Command) -> Result<(), String> {
        let status = command.status().map_err(|e| format!("{command:?}: {e}"))?;
        if status.success() { Ok(()) } else { Err(format!("{command:?} failed ({status})")) }
    }

    fn fetch(platform: &str, digest: &str, libs: &[&str], dest: &Path) -> Result<(), String> {
        let name = format!("dxc-{VERSION}-{platform}.tar.gz");
        // COMPUSHADY_DXC_DOWNLOAD_URL: another base (a mirror, or file:// for testing).
        let base = std::env::var("COMPUSHADY_DXC_DOWNLOAD_URL").unwrap_or_else(|_| format!("{BASE}{RELEASE}"));
        let url = format!("{}/{name}", base.trim_end_matches('/'));
        let tmp = dest.with_extension("partial");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
        let archive = tmp.join(&name);
        run(Command::new("curl").args(["-fsSL", "--retry", "3", "-o"]).arg(&archive).arg(&url))?;
        let got = sha256(&archive).map_err(|e| e.to_string())?;
        if got != digest {
            return Err(format!("{url}: SHA-256 {got}, expected {digest}"));
        }
        run(Command::new("tar").arg("-xzf").arg(&archive).arg("-C").arg(&tmp))?;
        std::fs::remove_file(&archive).map_err(|e| e.to_string())?;
        for lib in libs {
            if !tmp.join(lib).is_file() {
                return Err(format!("{name} has no {lib}"));
            }
        }
        let _ = std::fs::remove_dir_all(dest);
        std::fs::rename(&tmp, dest).map_err(|e| e.to_string())
    }

    pub fn download() {
        for var in ["COMPUSHADY_DXC_DOWNLOAD", "COMPUSHADY_DXC_DOWNLOAD_URL", "CARGO_NET_OFFLINE", "DOCS_RS"] {
            println!("cargo:rerun-if-env-changed={var}");
        }
        if std::env::var_os("DOCS_RS").is_some() || std::env::var("COMPUSHADY_DXC_DOWNLOAD").is_ok_and(|v| v == "0") {
            return;
        }
        // Other targets (Android, iOS, wasm...) have no archive. The feature is
        // on by default, so say nothing: DXC is searched at run time as usual.
        let Some(platform) = platform() else {
            return;
        };
        let (_, digest, libs) = ARCHIVES.iter().find(|(p, _, _)| *p == platform).unwrap();
        let profile = profile_dir();
        let dest = profile.join(".compushady-dxc").join(RELEASE).join(platform);
        let complete = libs.iter().all(|lib| dest.join(lib).is_file());
        if !complete {
            if std::env::var("CARGO_NET_OFFLINE").is_ok_and(|v| v == "true" || v == "1") {
                warn("offline: DXC not downloaded");
                return;
            }
            if let Err(e) = fetch(platform, digest, libs, &dest) {
                let _ = std::fs::remove_dir_all(dest.with_extension("partial"));
                warn(&format!("{e}; HLSL needs COMPUSHADY_DXC_PATH at run time"));
                return;
            }
        }
        println!("cargo:rustc-env=COMPUSHADY_DXC_BUILD_DIR={}", dest.display());
        // Next to the binaries too, so they can be shipped together. A copy that is loaded by a
        // running program cannot be replaced on Windows: keep it if it is the same file.
        for lib in libs.iter().copied() {
            let to = profile.join(lib);
            let same = std::fs::read(&to).ok().is_some_and(|old| std::fs::read(dest.join(lib)).ok() == Some(old));
            if !same {
                if let Err(e) = std::fs::copy(dest.join(lib), &to) {
                    warn(&format!("unable to copy {lib} to {}: {e}", profile.display()));
                }
            }
        }
    }
}
