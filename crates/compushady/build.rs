//! With the `dxc-download` feature (a default one): fetch the DirectX Shader Compiler for the
//! target platform, so HLSL works with no setup. Without it, this script does nothing.
//!
//! DXC is too big for crates.io (each platform is 10-18 MB compressed), so it comes from the
//! compushady GitHub release `dxc-<version>`: Microsoft's official libraries for Windows, and
//! builds of the same tag for Linux x86_64 and aarch64 (manylinux_2_28: glibc 2.28+) and macOS (universal, 11+),
//! which Microsoft does not publish. Archives are checked against the SHA-256 digests below.
//!
//! The libraries land in `<target>/<profile>/.compushady-dxc/<version>/<platform>/`, whose path
//! is compiled in (`COMPUSHADY_DXC_BUILD_DIR`), and are also copied next to the binaries in
//! `<target>/<profile>/`, to ship with them. Downloads are skipped on docs.rs, when offline
//! (`CARGO_NET_OFFLINE`) or with `COMPUSHADY_DXC_DOWNLOAD=0`: the build continues, and DXC is
//! then searched at run time as usual (`COMPUSHADY_DXC_PATH`, next to the executable, ...).
//! `curl` and `tar` must be available (they ship with Windows 10+, macOS and Linux).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "dxc-download")]
    dxc::download();
}

#[cfg(feature = "dxc-download")]
mod dxc {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use sha2::{Digest, Sha256};

    const VERSION: &str = "v1.9.2609";
    const BASE: &str = "https://github.com/rdeioris/compushady/releases/download/dxc-";
    /// platform -> (SHA-256 of `dxc-<version>-<platform>.tar.gz`, libraries in it)
    const ARCHIVES: &[(&str, &str, &[&str])] = &[
        ("windows-x64", "5103b5cb44c55ab1209398c192ac230c58e3f60f60cd62c6eabdafa292786a7b", &["dxcompiler.dll", "dxil.dll"]),
        ("windows-arm64", "a707f032ef0b8aa850b59db5e884f9cb83730472d209170cc693877bc485858f", &["dxcompiler.dll", "dxil.dll"]),
        ("linux-x64", "fc544b873b36150a60bf0960c46abce37c8e1bb9f53b12a1b40ed78456c5903e", &["libdxcompiler.so"]),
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
        let base = std::env::var("COMPUSHADY_DXC_DOWNLOAD_URL").unwrap_or_else(|_| format!("{BASE}{VERSION}"));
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
        let dest = profile.join(".compushady-dxc").join(VERSION).join(platform);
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
