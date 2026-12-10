//! The shader cache: what the compilers produced, kept on disk by content.
//!
//! Every compile (HLSL through DXC, WGSL and GLSL through naga, SPIR-V to MSL or GLSL through
//! SPIRV-Cross) first looks its inputs up here and stores its output afterwards, so a program
//! compiles each shader once per machine instead of once per run. An entry is named by a
//! SHA-256 over everything that can change the output: the source, the entry point, the
//! profile, the options, the output kind, and the compilers (compushady's version and a
//! fingerprint of its shader sources, the DXC build, the naga and SPIRV-Cross versions).
//! `#include`d files are not known before DXC asks for them, so an HLSL entry also lists every
//! file DXC asked for with a hash of its text, and counts as a hit only while the resolver
//! still gives the same texts. Failed compiles are never stored.
//!
//! The cache is on by default. Entries are single files under `shaders/` in the cache
//! directory: the platform's (`%LOCALAPPDATA%\compushady\cache`, `~/Library/Caches/compushady`,
//! `$XDG_CACHE_HOME/compushady` or `~/.cache/compushady`), or `COMPUSHADY_CACHE_DIR`.
//! `COMPUSHADY_CACHE=0` turns it off, `COMPUSHADY_CACHE_MAX_MB` sets the size cap (256 MB by
//! default; the least recently used entries go first). [`set_dir`], [`set_enabled`] and
//! [`set_max_size`] do the same from code and win over the environment. Files are written
//! under a temporary name and renamed, so processes sharing a directory never read half an
//! entry; one that is corrupt, truncated or unreadable is a miss, and is overwritten.
//!
//! On `wasm32` there is no file system: the cache is always off there.

use std::path::PathBuf;

use crate::Result;

/// What the cache did in this process, and what its directory holds now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// Compiles answered from the cache by this process.
    pub hits: u64,
    /// Compiles that found no usable entry (each one then ran the compiler).
    pub misses: u64,
    /// Entries in the cache directory.
    pub entries: u64,
    /// Their size in bytes.
    pub bytes: u64,
}

/// The default size cap.
pub const DEFAULT_MAX_SIZE: u64 = 256 << 20;

/// The cache directory (entries are under `shaders/` in it), `None` while the cache is off.
pub fn dir() -> Option<PathBuf> {
    imp::dir()
}

/// Use `dir` as the cache directory (created when first written to) and turn the cache on,
/// whatever the environment says.
pub fn set_dir(dir: impl Into<PathBuf>) {
    imp::set_dir(dir.into())
}

/// Turn the cache on or off, whatever `COMPUSHADY_CACHE` says. Turning it on without a
/// directory (no [`set_dir`], no `COMPUSHADY_CACHE_DIR`, no platform cache directory) leaves
/// it off.
pub fn set_enabled(enabled: bool) {
    imp::set_enabled(enabled)
}

/// The cache is on and has a directory.
pub fn is_enabled() -> bool {
    dir().is_some()
}

/// The size cap in bytes.
pub fn max_size() -> u64 {
    imp::max_size()
}

/// Set the size cap: when the entries outgrow it, the least recently used are deleted.
pub fn set_max_size(bytes: u64) {
    imp::set_max_size(bytes)
}

/// Delete every entry (and the driver pipeline caches kept beside them). A cache that is off
/// or has no directory yet has nothing to delete.
pub fn clear() -> Result<()> {
    imp::clear()
}

/// Hits and misses of this process, entries and bytes of the directory.
pub fn stats() -> CacheStats {
    imp::stats()
}

/// Write `payload` as a driver pipeline cache is stored at `path` (tests: a file whose
/// container is whole and whose contents the driver must refuse).
#[doc(hidden)]
pub fn write_pipeline_file(path: &std::path::Path, payload: &[u8]) -> bool {
    write_file(path, payload)
}

/// What the keys hold besides each compile's inputs: compushady's version, the fingerprint of
/// its shader sources and the versions of the compilers built into it (DXC is loaded at run
/// time, so its build is added by the compiles that use it).
#[doc(hidden)]
pub fn identity() -> &'static str {
    concat!("compushady ", env!("CARGO_PKG_VERSION"), " ", env!("COMPUSHADY_SHADERS_FINGERPRINT"), "; ", env!("COMPUSHADY_COMPILERS"))
}

#[allow(unused_imports)]
pub(crate) use imp::{Key, digest, fetch, key, name, pipeline_file, read_file, store, write_file};

/// A cache entry's payload as it is written: length-prefixed fields.
#[derive(Default)]
#[allow(dead_code)]
pub(crate) struct Writer(Vec<u8>);

#[allow(dead_code)]
impl Writer {
    pub fn u32(mut self, v: u32) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    pub fn bytes(mut self, v: &[u8]) -> Self {
        self.0.extend((v.len() as u64).to_le_bytes());
        self.0.extend(v);
        self
    }
    pub fn str(self, v: &str) -> Self {
        self.bytes(v.as_bytes())
    }
    pub fn finish(self) -> Vec<u8> {
        self.0
    }
}

/// Reads what [`Writer`] wrote; anything that does not fit is `None` (a miss).
#[allow(dead_code)]
pub(crate) struct Reader<'a>(pub &'a [u8]);

#[allow(dead_code)]
impl<'a> Reader<'a> {
    pub fn u32(&mut self) -> Option<u32> {
        let (head, rest) = self.0.split_at_checked(4)?;
        self.0 = rest;
        Some(u32::from_le_bytes(head.try_into().ok()?))
    }
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(8)?;
        let len = usize::try_from(u64::from_le_bytes(head.try_into().ok()?)).ok()?;
        let (value, rest) = rest.split_at_checked(len)?;
        self.0 = rest;
        Some(value)
    }
    pub fn str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.bytes()?).ok()
    }
    /// Nothing is left over.
    pub fn end(&self) -> Option<()> {
        self.0.is_empty().then_some(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    use sha2::{Digest, Sha256};

    use super::{CacheStats, DEFAULT_MAX_SIZE};
    use crate::{Error, Result};

    /// Starts every entry file; a new layout gets a new magic, and old entries become misses.
    const MAGIC: &[u8; 8] = b"CSHADER1";
    /// Bytes of the payload's SHA-256 kept after the magic.
    const SUM: usize = 16;
    const ENTRY_EXT: &str = "bin";
    const TMP_EXT: &str = "tmp";
    /// A temporary file this old belongs to a process that died while writing it.
    const STALE_TMP: Duration = Duration::from_secs(3600);

    static HITS: AtomicU64 = AtomicU64::new(0);
    static MISSES: AtomicU64 = AtomicU64::new(0);
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct State {
        enabled: bool,
        dir: Option<PathBuf>,
        max_size: u64,
        /// Bytes of the entries: counted at the first store, then added to. Too high after an
        /// entry is overwritten, which only brings the next count forward.
        size: Option<u64>,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    fn default_dir() -> Option<PathBuf> {
        let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        if let Some(dir) = var("COMPUSHADY_CACHE_DIR") {
            return Some(dir);
        }
        if cfg!(windows) {
            var("LOCALAPPDATA").map(|d| d.join("compushady").join("cache"))
        } else if cfg!(target_vendor = "apple") {
            var("HOME").map(|d| d.join("Library").join("Caches").join("compushady"))
        } else {
            var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|d| d.join(".cache"))).map(|d| d.join("compushady"))
        }
    }

    fn state<R>(f: impl FnOnce(&mut State) -> R) -> R {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        f(guard.get_or_insert_with(|| State {
            enabled: std::env::var("COMPUSHADY_CACHE").map_or(true, |v| v.trim() != "0"),
            dir: default_dir(),
            max_size: std::env::var("COMPUSHADY_CACHE_MAX_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(DEFAULT_MAX_SIZE, |mb| mb.saturating_mul(1 << 20)),
            size: None,
        }))
    }

    pub fn dir() -> Option<PathBuf> {
        state(|s| s.dir.clone().filter(|_| s.enabled))
    }

    pub fn set_dir(dir: PathBuf) {
        state(|s| {
            s.enabled = true;
            s.dir = Some(dir);
            s.size = None;
        })
    }

    pub fn set_enabled(enabled: bool) {
        state(|s| s.enabled = enabled)
    }

    pub fn max_size() -> u64 {
        state(|s| s.max_size)
    }

    pub fn set_max_size(bytes: u64) {
        state(|s| {
            s.max_size = bytes;
            // The next store counts the directory again, and evicts if it is over.
            s.size = None;
        })
    }

    fn shaders_dir() -> Option<PathBuf> {
        dir().map(|d| d.join("shaders"))
    }

    /// The file of `backend`'s driver pipeline cache (`BackendOptions::pipeline_cache`) for the
    /// adapter and driver `fill` describes, `None` while the cache is off. The compilers are
    /// not part of its name: the driver checks what it is given.
    pub fn pipeline_file(backend: &str, fill: impl FnOnce(&mut Key)) -> Option<PathBuf> {
        let dir = dir()?.join("pipelines");
        Some(dir.join(format!("{backend}-{}.{ENTRY_EXT}", &name(fill)[..16])))
    }

    /// The SHA-256 of what `fill` adds, in hex.
    pub fn name(fill: impl FnOnce(&mut Key)) -> String {
        let mut key = Key(Sha256::new());
        fill(&mut key);
        key.name()
    }

    /// The files of `dir` with `ext`: path, size, last use.
    fn files(dir: &Path, ext: &str) -> Vec<(PathBuf, u64, SystemTime)> {
        let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
        entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == ext))
            .filter_map(|e| {
                let meta = e.metadata().ok()?;
                meta.is_file().then(|| (e.path(), meta.len(), meta.modified().unwrap_or(SystemTime::UNIX_EPOCH)))
            })
            .collect()
    }

    pub fn clear() -> Result<()> {
        let Some(base) = dir() else { return Ok(()) };
        let mut failed = None;
        for (dir, exts) in [(base.join("shaders"), [ENTRY_EXT, TMP_EXT]), (base.join("pipelines"), [ENTRY_EXT, TMP_EXT])] {
            for ext in exts {
                for (path, _, _) in files(&dir, ext) {
                    match std::fs::remove_file(&path) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => failed = Some(format!("{}: {e}", path.display())),
                        _ => {}
                    }
                }
            }
        }
        state(|s| s.size = None);
        failed.map_or(Ok(()), |f| Err(Error::Io(f)))
    }

    pub fn stats() -> CacheStats {
        let entries = shaders_dir().map(|d| files(&d, ENTRY_EXT)).unwrap_or_default();
        CacheStats { hits: HITS.load(Ordering::Relaxed), misses: MISSES.load(Ordering::Relaxed), entries: entries.len() as u64, bytes: entries.iter().map(|e| e.1).sum() }
    }

    /// The name of an entry: a hash of everything its compile depends on.
    pub struct Key(Sha256);

    impl Key {
        pub fn u32(&mut self, v: u32) -> &mut Self {
            self.0.update(v.to_le_bytes());
            self
        }
        /// Length first, so two fields never read as one.
        pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
            self.0.update((v.len() as u64).to_le_bytes());
            self.0.update(v);
            self
        }
        pub fn str(&mut self, v: &str) -> &mut Self {
            self.bytes(v.as_bytes())
        }
        pub fn strs<S: AsRef<str>>(&mut self, v: &[S]) -> &mut Self {
            self.u32(v.len() as u32);
            for s in v {
                self.str(s.as_ref());
            }
            self
        }
        fn name(self) -> String {
            self.0.finalize().iter().map(|b| format!("{b:02x}")).collect()
        }
    }

    /// The entry's file for a compile of `kind` with the inputs `fill` adds, `None` while the
    /// cache is off (then nothing is hashed).
    pub fn key(kind: &str, fill: impl FnOnce(&mut Key)) -> Option<PathBuf> {
        let dir = shaders_dir()?;
        let mut key = Key(Sha256::new());
        key.str(super::identity()).str(kind);
        fill(&mut key);
        Some(dir.join(format!("{}.{ENTRY_EXT}", key.name())))
    }

    /// SHA-256.
    pub fn digest(data: &[u8]) -> [u8; 32] {
        Sha256::digest(data).into()
    }

    fn sum(payload: &[u8]) -> [u8; SUM] {
        let mut sum = [0; SUM];
        sum.copy_from_slice(&Sha256::digest(payload)[..SUM]);
        sum
    }

    /// The payload of an entry file, if it is whole. Reading it marks it as used now.
    pub fn read_file(path: &Path) -> Option<Vec<u8>> {
        // Write access is only for the time stamp: a read-only directory still serves hits.
        let mut file = std::fs::File::options().read(true).write(true).open(path).or_else(|_| std::fs::File::open(path)).ok()?;
        let mut data = Vec::new();
        file.read_to_end(&mut data).ok()?;
        let payload = data.strip_prefix(MAGIC)?;
        let (stored, payload) = payload.split_at_checked(SUM)?;
        if stored != sum(payload) {
            return None;
        }
        let _ = file.set_modified(SystemTime::now());
        Some(payload.to_vec())
    }

    /// The entry at `key` as `decode` reads it: a hit when there is one and `decode` accepts it,
    /// else a miss (no file, a damaged one, or what `decode` refuses, such as an entry whose
    /// includes changed).
    pub fn fetch<T>(key: &Option<PathBuf>, decode: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
        let key = key.as_ref()?;
        let found = read_file(key).and_then(|payload| decode(&payload));
        if found.is_some() { &HITS } else { &MISSES }.fetch_add(1, Ordering::Relaxed);
        found
    }

    /// Write `payload` as the entry at `key`: under a temporary name, then renamed, so no reader
    /// (in this process or another) ever sees part of it. Failures are ignored: the next compile
    /// is a miss again.
    pub fn store(key: &Option<PathBuf>, payload: &[u8]) {
        let Some(path) = key else { return };
        let Some(dir) = path.parent() else { return };
        let max = max_size();
        let len = (MAGIC.len() + SUM + payload.len()) as u64;
        if len > max || !write_file(path, payload) {
            return;
        }
        let over = state(|s| match &mut s.size {
            // Still the directory this entry went to (`set_dir` resets the count).
            Some(size) if s.dir.as_deref().is_some_and(|d| dir.starts_with(d)) => {
                *size += len;
                *size > s.max_size
            }
            _ => true,
        });
        if over {
            let size = evict(dir, max);
            state(|s| {
                if s.dir.as_deref().is_some_and(|d| dir.starts_with(d)) {
                    s.size = Some(size);
                }
            });
        }
    }

    /// `payload` as the file at `path`, with the magic and checksum [`read_file`] checks:
    /// written under a temporary name in the same directory, then renamed over `path`.
    pub fn write_file(path: &Path, payload: &[u8]) -> bool {
        let Some(dir) = path.parent() else { return false };
        if std::fs::create_dir_all(dir).is_err() {
            return false;
        }
        let tmp = path.with_extension(format!("{}-{}.{TMP_EXT}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed)));
        let written = std::fs::File::create(&tmp).and_then(|mut file| {
            file.write_all(MAGIC)?;
            file.write_all(&sum(payload))?;
            file.write_all(payload)
        });
        if written.is_err() || std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        true
    }

    /// Count the entries of `dir` and, when they hold more than `max` bytes, delete the least
    /// recently used until an eighth of `max` is free again. Returns the bytes left.
    fn evict(dir: &Path, max: u64) -> u64 {
        let now = SystemTime::now();
        for (path, _, modified) in files(dir, TMP_EXT) {
            if now.duration_since(modified).is_ok_and(|age| age > STALE_TMP) {
                let _ = std::fs::remove_file(path);
            }
        }
        let mut entries = files(dir, ENTRY_EXT);
        let mut size: u64 = entries.iter().map(|e| e.1).sum();
        if size <= max {
            return size;
        }
        entries.sort_by_key(|e| e.2);
        let target = max - max / 8;
        for (path, len, _) in entries {
            if size <= target {
                break;
            }
            // Gone already (another process evicting) counts as deleted.
            if std::fs::remove_file(&path).is_ok() || !path.exists() {
                size -= len;
            }
        }
        size
    }
}

// What the native backends alone call is unused here.
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
mod imp {
    use std::path::PathBuf;

    use super::{CacheStats, DEFAULT_MAX_SIZE};
    use crate::Result;

    pub fn dir() -> Option<PathBuf> {
        None
    }
    pub fn set_dir(_dir: PathBuf) {}
    pub fn set_enabled(_enabled: bool) {}
    pub fn max_size() -> u64 {
        DEFAULT_MAX_SIZE
    }
    pub fn set_max_size(_bytes: u64) {}
    pub fn pipeline_file(_backend: &str, _fill: impl FnOnce(&mut Key)) -> Option<PathBuf> {
        None
    }
    pub fn name(_fill: impl FnOnce(&mut Key)) -> String {
        String::new()
    }
    pub fn read_file(_path: &std::path::Path) -> Option<Vec<u8>> {
        None
    }
    pub fn write_file(_path: &std::path::Path, _payload: &[u8]) -> bool {
        false
    }
    pub fn clear() -> Result<()> {
        Ok(())
    }
    pub fn stats() -> CacheStats {
        CacheStats::default()
    }

    pub struct Key;

    impl Key {
        pub fn u32(&mut self, _v: u32) -> &mut Self {
            self
        }
        pub fn bytes(&mut self, _v: &[u8]) -> &mut Self {
            self
        }
        pub fn str(&mut self, _v: &str) -> &mut Self {
            self
        }
        pub fn strs<S: AsRef<str>>(&mut self, _v: &[S]) -> &mut Self {
            self
        }
    }

    pub fn key(_kind: &str, _fill: impl FnOnce(&mut Key)) -> Option<PathBuf> {
        None
    }
    pub fn fetch<T>(_key: &Option<PathBuf>, _decode: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
        None
    }
    pub fn store(_key: &Option<PathBuf>, _payload: &[u8]) {}
    pub fn digest(_data: &[u8]) -> [u8; 32] {
        [0; 32]
    }
}
