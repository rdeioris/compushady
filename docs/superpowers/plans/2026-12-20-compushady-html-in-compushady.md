# HTML pages in compushady itself Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `compushady.html` works out of the box with `pip install compushady` on Windows, Linux (x86-64 and aarch64) and macOS, and the Android C library has `compushady_html_*`; only the browser package (npm, `compushady-wasm`) is without HTML pages. The separate `compushady-html` package goes away before it was ever uploaded.

**Architecture:** The Cargo feature `html` of `crates/compushady-capi` becomes a default feature, as `utils` already is part of that library. Every build of `compushady_native` (the Python wheels, Android, a source checkout) then has HTML pages. `compushady-wasm` does not depend on `compushady-capi`, so the browser package is unaffected. The Rust crate `compushady` keeps `html` opt-in, like `utils`. The Python side loses the code that found, checked and loaded the other package's library; `setup.py` and `scripts/release.py` go back to one wheel per platform.

**Tech Stack:** Rust 1.96 (Blitz; the rest of the workspace stays 1.88), Python ctypes (3.6+), setuptools, `scripts/release.py` (manylinux_2_28 Docker on Linux x86-64 and aarch64, universal2 on macOS), Android NDK 27.

**Spec:** `docs/superpowers/specs/2026-12-15-compushady-html-design.md` (section "C ABI and Python", rewritten by Task 4).

## Global Constraints

- Commits: short human subjects, no `Co-Authored-By`, no `Generated with`, no AI line. Never push, never upload a wheel, never run `release.py publish`. No machine addresses, user names or device serials in committed files (origin is a public repository).
- Work happens in the worktree `.claude/worktrees/html-in-compushady` on branch `html-in-compushady`. `main` is not touched; merging needs the user's word.
- **No GPU work on this Windows machine:** its RTX 3070 drives the user's headset tests. Rust and Python tests here run only on D3D12's software adapter: `COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, plus `COMPUSHADY_HTML_WARP=1` for the Rust html tests; `cargo test -p compushady-capi` also needs `-- --skip tlas_` (they crash on WARP, on main too). Never set `COMPUSHADY_HTML_GPU` here; never run `scripts/release.py test` here (it opens Vulkan and wgpu): Task 5 has the Windows smoke command. Never run `cargo fmt` in `crates/compushady`.
- **Disks:** F: and X: are full, C: had 57 GB and R: 71 GB free on 2026-12-20. Windows cargo builds use `CARGO_TARGET_DIR=R:/cs-html-pkg-target` (Android: `R:/cs-html-pkg-android`), `-j 3`, `--locked`, `COMPUSHADY_DXC_DOWNLOAD=0`. Check `df -h /c /r` before each build; with less than 20 GB free on the drive it writes to, stop and report.
- **Remote machines** (their hosts are in `scripts/release.local.json`, gitignored; this plan never names them). Linux x86-64: GPU runs under `flock ~/refcheck/.measure.lock`. Mac: no `timeout`, use `perl -e 'alarm shift; exec @ARGV' <secs> <cmd>`. Raspberry Pi 5 (`linux-arm64`): `. ~/.cargo/env` first. Each is used only through `scripts/release.py` (its configured release folder) and for the commands this plan gives; no installs, no sudo; on the Pi a Rust older than 1.96 is a stop-and-ask, not an update.
- **Android:** the Lenovo tablet over adb is the test device (Task 5); only `/data/local/tmp/cs-html` is used on it. The Quest 2 is not used.
- No new Python dependency; Python 3.6 compatible code.

---

## File structure

| File | Change | Task |
|---|---|---|
| `crates/compushady-capi/Cargo.toml` | `html` on by default, `rust-version = "1.96"` | 1 |
| `python/compushady/_native.py` | no lookup of another package's library | 2 |
| `python/compushady/html.py` | docstring and `ImportError` text | 2 |
| `setup.py` | one package again, ships `LICENSES.txt` | 2 |
| `python/compushady/LICENSES.txt` | moved from `python-html/compushady_html/`, first paragraph reworded | 2 |
| `python-html/`, `test/test_html_package.py` | deleted | 2 |
| `scripts/release.py`, `scripts/release_smoke.py` | one wheel per platform; the smoke test always draws a page | 3 |
| `README.md`, `Build.md`, `examples/html_hud.py`, spec | say so | 4 |
| spec | the wheels built and their sizes | 5 |

---

### Task 1: HTML pages in every compushady library

**Files:**
- Modify: `crates/compushady-capi/Cargo.toml`

**Interfaces:**
- Produces: `cargo build -p compushady-capi` builds `compushady_native` with `compushady_html_*`; `--no-default-features` builds it without. Later tasks build with no feature arguments.

- [ ] **Step 1: See that a plain build has no HTML today**

```bash
cd .claude/worktrees/html-in-compushady
export CARGO_TARGET_DIR=R:/cs-html-pkg-target COMPUSHADY_DXC_DOWNLOAD=0
cargo build -j 3 --locked --release -p compushady-capi
python - <<'EOF'
import ctypes; lib = ctypes.CDLL("R:/cs-html-pkg-target/release/compushady_native.dll")
print(hasattr(lib, "compushady_html_create"))
EOF
```

Expected: `False`.

- [ ] **Step 2: Turn the feature on by default**

In `crates/compushady-capi/Cargo.toml` replace

```toml
rust-version.workspace = true
```

with

```toml
# Blitz (the html feature, on by default) needs 1.96; the compushady crate itself needs 1.88.
rust-version = "1.96"
```

and replace

```toml
[features]
# Gamepads on Linux: they need libudev (headers to build, libudev.so.1 to run). Windows and macOS always have them.
gamepad = ["compushady/utils-gamepad"]
# HTML pages (compushady::html): the library of the compushady-html package. Needs Rust 1.96.
html = ["compushady/html"]
```

with

```toml
[features]
default = ["html"]
# Gamepads on Linux: they need libudev (headers to build, libudev.so.1 to run). Windows and macOS always have them.
gamepad = ["compushady/utils-gamepad"]
# HTML pages (compushady::html, compushady_html_* in src/html.rs), in every build of the library:
# the Python wheels and Android. --no-default-features leaves them out (Blitz is about 18 MB).
html = ["compushady/html"]
```

- [ ] **Step 3: See that the plain build has HTML now, and the other one does not**

```bash
cargo build -j 3 --locked --release -p compushady-capi
python - <<'EOF'
import ctypes; lib = ctypes.CDLL("R:/cs-html-pkg-target/release/compushady_native.dll")
print(hasattr(lib, "compushady_html_create"))
EOF
cargo check -j 3 --locked -p compushady-capi --no-default-features
git diff --exit-code Cargo.lock
```

Expected: `True`; the check finishes; `Cargo.lock` unchanged.

- [ ] **Step 4: The C library's tests, on the software adapter only**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 \
  cargo test -j 3 --locked -p compushady-capi -- --skip tlas_
```

Expected: every test passes, `html::tests::event_strings_live_in_the_list` among them (it ran only with `--features html` before).

- [ ] **Step 5: Android builds it too**

```bash
A="${ANDROID_HOME:-$LOCALAPPDATA/Android/Sdk}"; N="$A/ndk/27.2.12479018/toolchains/llvm/prebuilt/windows-x86_64/bin"
CARGO_TARGET_DIR=R:/cs-html-pkg-android \
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$N/aarch64-linux-android30-clang.cmd" \
CC_aarch64_linux_android="$N/aarch64-linux-android30-clang.cmd" \
CXX_aarch64_linux_android="$N/aarch64-linux-android30-clang++.cmd" \
AR_aarch64_linux_android="$N/llvm-ar.exe" \
  cargo build -j 3 --locked --release --target aarch64-linux-android -p compushady-capi
"$N/llvm-nm.exe" -D --defined-only R:/cs-html-pkg-android/aarch64-linux-android/release/libcompushady_native.so | grep -c compushady_html_
"$N/llvm-readelf.exe" -d R:/cs-html-pkg-android/aarch64-linux-android/release/libcompushady_native.so | grep NEEDED
```

Expected: `27`; NEEDED only `libdl.so`, `libc++_shared.so`, `libm.so`, `libc.so` (no fontconfig: Android's fonts come through fontique's Android backend).

- [ ] **Step 6: Commit**

```bash
git add crates/compushady-capi/Cargo.toml
git commit -m "compushady-capi: HTML pages by default"
```

---

### Task 2: One Python package

**Files:**
- Modify: `python/compushady/_native.py`, `python/compushady/html.py`, `setup.py`
- Move: `python-html/compushady_html/LICENSES.txt` → `python/compushady/LICENSES.txt`
- Delete: `python-html/` (all of it), `test/test_html_package.py`

**Interfaces:**
- Consumes: Task 1's library with `compushady_html_*`.
- Produces: `setup.py` builds the wheel `compushady` only, with `compushady/LICENSES.txt` in it and no `lib/VERSION`. `compushady.html` imports wherever the loaded library has `compushady_html_create`, else raises `ImportError("this compushady library was built without HTML pages (the html feature of compushady-capi)")`.

- [ ] **Step 1: `_native.py` loads one library**

Delete the two functions `_version_in` and `_html_library` (from `def _version_in(directory):` down to the `return path` that ends `_html_library`, and the blank lines after it), and in `_load` replace

```python
    if os.environ.get("COMPUSHADY_NATIVE_LIB"):
        candidates.append(os.environ["COMPUSHADY_NATIVE_LIB"])
    html = _html_library(name)  # None when COMPUSHADY_NATIVE_LIB is set
    if html:
        candidates.append(html)
    candidates.append(os.path.join(lib_dir, name))
```

with

```python
    if os.environ.get("COMPUSHADY_NATIVE_LIB"):
        candidates.append(os.environ["COMPUSHADY_NATIVE_LIB"])
    candidates.append(os.path.join(lib_dir, name))
```

and

```python
            os.environ.setdefault("COMPUSHADY_LIB_DIR", lib_dir)
            try:
                return ctypes.CDLL(path)
            except OSError as e:
                if path != html:
                    raise
                warnings.warn("compushady-html is not used, loading {0} failed: {1}".format(path, e), RuntimeWarning)
```

with

```python
            os.environ.setdefault("COMPUSHADY_LIB_DIR", lib_dir)
            return ctypes.CDLL(path)
```

`import warnings` stays (other code in the file uses it).

- [ ] **Step 2: `html.py` says where HTML pages are**

In `python/compushady/html.py` replace

```python
Needs the compushady-html package: ``pip install compushady[html]``. No JavaScript runs and
nothing is fetched from the network.
```

with

```python
Part of compushady's native library (the ``html`` feature of ``compushady-capi``, on by default).
No JavaScript runs and nothing is fetched from the network.
```

and

```python
    raise ImportError("this compushady library has no HTML pages: pip install compushady[html]")
```

with

```python
    raise ImportError("this compushady library was built without HTML pages (the html feature of compushady-capi)")
```

- [ ] **Step 3: `setup.py` back to one package, with the licence list**

```bash
git checkout 41add69^ -- setup.py
```

(41add69 "Python: the compushady-html package" is the only commit that changed `setup.py` since; this restores the one-package file.) Then in `setup.py` replace

```python
    package_dir={"": "python"},
    packages=["compushady", "compushady.backends", "compushady.shaders"],
```

with

```python
    package_dir={"": "python"},
    packages=["compushady", "compushady.backends", "compushady.shaders"],
    # The licences of what the native library is built from beyond compushady's own (HTML pages).
    package_data={"compushady": ["LICENSES.txt"]},
```

- [ ] **Step 4: Move the licence list and delete the other package**

```bash
git mv python-html/compushady_html/LICENSES.txt python/compushady/LICENSES.txt
git rm -r -q python-html test/test_html_package.py
```

In `python/compushady/LICENSES.txt` replace the first paragraph

```text
The native library in lib/ is compushady (MIT, see LICENSE) with HTML pages. These are drawn
through Blitz (https://github.com/DioxusLabs/blitz, MIT or Apache-2.0) and the crates it uses,
```

with

```text
The native library in lib/ is compushady (MIT, see LICENSE). Its HTML pages are drawn
through Blitz (https://github.com/DioxusLabs/blitz, MIT or Apache-2.0) and the crates it uses,
```

(the rest of the file is unchanged).

- [ ] **Step 5: Nothing else refers to the package**

```bash
git grep -n -iE "compushady[-_]html\b|compushady\[html\]|_html_library|COMPUSHADY_PACKAGE|python-html" -- . ':!docs/superpowers/plans' ':!docs/superpowers/specs' ':!scripts' ':!README.md' ':!Build.md' ':!examples'
```

Expected: only the URL constant `file:///compushady-html/` and the test host names in `crates/compushady/src/html/resources.rs` and `crates/compushady/tests/html_resources.rs` (they are names, not the package). Tasks 3 and 4 handle `scripts`, the docs and the example.

- [ ] **Step 6: The Python tests, on the software adapter**

```bash
cd test
COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 PYTHONPATH=../python PYTHONDONTWRITEBYTECODE=1 \
COMPUSHADY_NATIVE_LIB=R:/cs-html-pkg-target/release/compushady_native.dll \
  python -m unittest test_html test_capi test_command_list 2>&1 | tail -4
cd ..
```

Expected: `OK` (the known D3D12 warning ids 820/821 may print). `test_html` must run its 9 tests, not skip.

- [ ] **Step 7: The wheel has the licence list, no VERSION and no second package**

```bash
rm -rf build/lib build/bdist* && COMPUSHADY_NATIVE_LIB=R:/cs-html-pkg-target/release/compushady_native.dll \
  py -3.6 setup.py -q bdist_wheel -d R:/cs-html-pkg-wheel 2>&1 | tail -2
python -m zipfile -l R:/cs-html-pkg-wheel/compushady-*.whl | grep -E "LICENSES|/lib/|html"
rm -rf R:/cs-html-pkg-wheel build/lib build/bdist*
```

Expected: `compushady/LICENSES.txt`, `compushady/html.py`, `compushady/lib/compushady_native.dll`; no `VERSION`, no `compushady_html`. (`py -3.6` is the release build's Python and has `wheel`; the default Python here has not. The DXC files from `third_party/dxc/windows-x64` are in it too; that is fine.)

- [ ] **Step 8: Commit**

```bash
git add -A setup.py python/compushady python-html test/test_html_package.py
git commit -m "Python: HTML pages in compushady itself, no compushady-html package"
```

---

### Task 3: One wheel per platform in the release script

**Files:**
- Modify: `scripts/release.py`, `scripts/release_smoke.py`

**Interfaces:**
- Consumes: Task 1 (a plain `cargo build -p compushady-capi` has HTML pages), Task 2 (one package).
- Produces: `release.py build` makes one `compushady` wheel per platform, without `--packages`; `release.py test` installs it alone; `release_smoke.py` draws a page on every backend and fails when `compushady.html` does not import.

- [ ] **Step 1: Restore the one-package script**

```bash
git checkout 95b33b9^ -- scripts/release.py scripts/release_smoke.py
```

(95b33b9 "release.py: the compushady-html wheels" made the two-package version; the only later change, in d2349bf, is the `--allow-missing` log line restored in Step 2.)

- [ ] **Step 2: Put back the `--allow-missing` log line**

In `scripts/release.py`, in `command_publish`, replace

```python
        if missing and not args.allow_missing:
            sys.exit("no wheel for {0} (build it, or pass --allow-missing)".format(", ".join(missing)))
        run([sys.executable, "-m", "twine", "check"] + wheels)
```

with

```python
        if missing and not args.allow_missing:
            sys.exit("no wheel for {0} (build it, or pass --allow-missing)".format(", ".join(missing)))
        if missing:
            log("no wheel for {0}: going on (--allow-missing)".format(", ".join(missing)))
        run([sys.executable, "-m", "twine", "check"] + wheels)
```

(If the restored text differs, show it in the report and make the same change.)

- [ ] **Step 3: Say what the wheels hold**

In the module docstring of `scripts/release.py`, after the line `    python scripts/release.py publish --crate [--dry-run]` and its blank line, insert

```text
Every wheel's native library has HTML pages (compushady.html: the html feature of
compushady-capi, on by default), so every build host needs Rust 1.96.
```

followed by a blank line.

- [ ] **Step 4: The smoke test always draws a page**

`scripts/release_smoke.py` after Step 1 is the version without HTML. Add the page check:

In the docstring replace

```text
on the command line (default: the platform default). Python 3.6 compatible, no numpy.
```

with

```text
on the command line (default: the platform default) and draws an HTML page on each.
Python 3.6 compatible, no numpy.
```

(if the restored docstring words it differently, keep its words and add "and draws an HTML page on each").

In `run_backend`, replace the final

```python
    print("  {0}: {1} OK".format(compushady.get_backend().name, device.name))
```

with

```python
    html = run_html()
    print("  {0}: {1} OK, {2}".format(compushady.get_backend().name, device.name, html))
```

(if the restored line differs, replace whatever prints the backend's result the same way), and add after `run_backend`:

```python
def run_html():
    """A page with a red box on a blue texture; an ImportError here is a failure."""
    from compushady import Buffer, Texture2D, HEAP_READBACK
    from compushady.formats import R8G8B8A8_UNORM
    from compushady.html import HtmlView

    view = HtmlView(32, 16)
    view.load_html("<body style='margin:0'><div style='width:8px;height:8px;background:#f00'></div>")
    view.update()
    target = Texture2D(32, 16, R8G8B8A8_UNORM)
    view.render_to(target, clear=(0, 0, 1, 1))
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    data = readback.readback()
    inside, outside = data[4 * 4:5 * 4], data[20 * 4:21 * 4]
    if inside != b"\xff\x00\x00\xff" or outside != b"\x00\x00\xff\xff":
        sys.exit("wrong HTML pixels: {0!r} {1!r}".format(inside, outside))
    return "HTML OK"
```

- [ ] **Step 5: Check the scripts**

```bash
python -m py_compile scripts/release.py scripts/release_smoke.py
python scripts/release.py build --help | grep -c packages
git grep -n -iE "compushady[-_]html|packages|PACKAGES" -- scripts/release.py scripts/release_smoke.py
git diff 95b33b9^ -- scripts/release.py scripts/release_smoke.py | grep '^[-+]' | grep -v '^[-+][-+]'
```

Expected: compiles; `0`; no matches; the diff against the old script is exactly Steps 2 to 4.

- [ ] **Step 6: Commit**

```bash
git add scripts/release.py scripts/release_smoke.py
git commit -m "release.py: one wheel per platform, with HTML pages"
```

---

### Task 4: Docs

**Files:**
- Modify: `README.md`, `Build.md`, `examples/html_hud.py`, `docs/superpowers/specs/2026-12-15-compushady-html-design.md`

- [ ] **Step 1: README**

In `README.md`, section `### compushady.html`, replace

````text
HTML and CSS drawn by the GPU into a texture you already have, over what it holds: HUDs, panels,
menus. It is an optional package (a wheel of 13 to 27 MB: compushady's native library, built with the
[Blitz](https://github.com/DioxusLabs/blitz) engine). Its wheels are for Windows x64, Linux x86_64 and
macOS (universal2); while the 1.0 versions are pre-releases, pip needs `--pre`:

```sh
pip install --pre compushady[html]
```
````

with

```text
HTML and CSS drawn by the GPU into a texture you already have, over what it holds: HUDs, panels,
menus, through the [Blitz](https://github.com/DioxusLabs/blitz) engine. It is part of compushady on
Windows, Linux (x86_64 and aarch64) and macOS; on Android the C library has it (`compushady_html_*`).
The browser package (npm) has no HTML pages.
```

and replace

```text
In a source checkout, `cargo build --release -p compushady-capi --features html` (Rust 1.96) builds
the library with it.
```

with

```text
In a source checkout, `cargo build --release -p compushady-capi` (Rust 1.96) builds the library with
it; `--no-default-features` builds it without (about 18 MB smaller).
```

- [ ] **Step 2: Build.md**

In `Build.md`, section `## Releasing (local machines, no CI)`, replace

```text
`scripts/release.py` builds the wheels from a git commit on four machines and smoke tests them. Each
machine builds two wheels: `compushady` and `compushady-html` (the native library built with the
`html` feature, what `pip install compushady[html]` adds; the build host needs Rust 1.96 for it,
`--packages` picks one):
```

with

```text
`scripts/release.py` builds the wheels from a git commit on four machines and smoke tests them, one
wheel per machine. The native library has HTML pages (the `html` feature of `compushady-capi`, on by
default), so every build host needs Rust 1.96:
```

and replace

```text
* Linux aarch64 (`linux-arm64`): the same on an aarch64 host with Docker (a Raspberry Pi 5 works; the
  html wheel has not been built there yet);
```

with

```text
* Linux aarch64 (`linux-arm64`): the same on an aarch64 host with Docker (a Raspberry Pi 5 works);
```

and replace `* macOS: over ssh, one `universal2` wheel of each (arm64 + x86_64 lipo'd)` with `* macOS: over ssh, one `universal2` wheel (arm64 + x86_64 lipo'd)`.

Then `git grep -n -i "html" Build.md` and fix any other sentence that still speaks of two wheels or `compushady-html`.

- [ ] **Step 3: The example**

In `examples/html_hud.py` replace the first line

```python
"""An HTML and CSS HUD over a moving scene, in a window: pip install compushady[html].
```

with

```python
"""An HTML and CSS HUD over a moving scene, in a window.
```

- [ ] **Step 4: The spec**

In `docs/superpowers/specs/2026-12-15-compushady-html-design.md`, section `## C ABI and Python`, replace the first paragraph (from `Blitz is large:` to `` `compushady_html_*`. ``) with

```text
Blitz is large: `compushady_native` is 17.1 MB on Windows without it and 35.3 MB with it. It is in
the library anyway: the Cargo feature `html` of `crates/compushady-capi` is on by default, so the
compushady wheels (Windows, Linux x86-64 and aarch64, macOS) and the Android C library have HTML
pages; only the browser package (WebGPU, `crates/compushady-wasm`, which does not use
`compushady-capi`) has none, and the Rust crate keeps `html` opt-in, like `utils`. `compushady.html`
is a module of the package that raises `ImportError` when the loaded library has no
`compushady_html_*` (a library built with `--no-default-features`). Stage 5 first made it a separate
wheel, `compushady-html`, whose library `import compushady` loaded in place of its own; it was dropped
before any upload (December 2026): a second package to keep in step with the first, and a way for
pip to mix versions, to spare 18 MB.
```

In the same section replace the bullet

```text
- **Wheels built**: both wheels (`compushady` and `compushady-html`) were built on Windows, on Linux
  x86-64 (`manylinux_2_28`) and on macOS (universal2), and smoke tested there. Linux arm64 was not
  built.
```

with

```text
- **Wheels built**: see Task 5 of `docs/superpowers/plans/2026-12-20-compushady-html-in-compushady.md`
  (filled in by it).
```

and in the status line at the top (`Date: 2026-12-15. Status: ...`), replace `C ABI and `compushady.html` in Python)` with `C ABI and `compushady.html` in Python, part of every compushady wheel)`.

- [ ] **Step 5: Check**

```bash
git grep -n -iE "compushady\[html\]|compushady-html (wheel|package)|two wheels|--packages|python-html" -- README.md Build.md examples docs/superpowers/specs
```

Expected: nothing.

- [ ] **Step 6: Commit**

```bash
git add README.md Build.md examples/html_hud.py docs/superpowers/specs/2026-12-15-compushady-html-design.md
git commit -m "docs: HTML pages are part of compushady"
```

---

### Task 5: The wheels, the Pi and Android

This task runs builds and tests; its only code change is the spec's "Wheels built" bullet. The user's go-ahead for this plan covers the release folders on the Linux, Mac and Pi hosts and the Lenovo tablet; nothing is uploaded.

**Files:**
- Modify: `docs/superpowers/specs/2026-12-15-compushady-html-design.md` (the "Wheels built" bullet)

- [ ] **Step 1: The Pi has Rust 1.96 or newer**

```bash
python - <<'EOF'
import json, subprocess
host = json.load(open("scripts/release.local.json"))["linux_arm64_host"]
print(subprocess.run(["ssh", "-o", "BatchMode=yes", host, ". ~/.cargo/env; rustc --version; docker --version; df -h /var/tmp | tail -1"], capture_output=True, text=True).stdout)
EOF
```

Expected: `rustc 1.96` or newer, Docker present, several GB free. An older Rust or no Docker: **stop and report** (updating the toolchain is the user's call).

- [ ] **Step 2: Build every wheel**

Check free space on C: first (`df -h /c`; the Windows build goes to `build/release` in the worktree; stop under 20 GB). Then:

```bash
python scripts/release.py build --only windows,linux,macos,linux-arm64 2>&1 | tail -15
```

(run in the background; the Pi's build takes the longest.) Expected: four `compushady-*.whl` in `dist/release/<version>/`, one per platform, no `compushady_html-*`. Record each wheel's size and the native library's size inside (`python -m zipfile -l <wheel> | grep compushady_native`).

- [ ] **Step 3: Smoke tests on Linux, Mac and the Pi**

```bash
python scripts/release.py test --only linux,macos,linux-arm64 2>&1 | tail -30
```

Expected: every backend line ends `OK, HTML OK`; `all smoke tests passed`. If the Pi's GPU (v3d) cannot draw the page, record the error exactly (backend, message) and continue: that is a finding for the report, not a plan change.

- [ ] **Step 4: The Windows wheel, on the software adapter only**

Never `release.py test` here (Global Constraints).

```bash
V=R:/cs-html-pkg-venv; rm -rf $V; py -3.6 -m venv $V && $V/Scripts/python.exe -m pip install -q --no-index dist/release/*/compushady-*-win_amd64.whl
cd $V && COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 Scripts/python.exe "$OLDPWD/scripts/release_smoke.py" d3d12 2>&1 | grep -v " \[id 82[01]\]"; cd "$OLDPWD"
rm -rf $V
```

Expected: `d3d12: Microsoft Basic Render Driver OK, HTML OK` and `smoke test passed`. Repeat with `py -3.14`.

- [ ] **Step 5: `test_html` on the Pi, against the installed wheel**

```bash
python - <<'EOF'
import json, subprocess
c = json.load(open("scripts/release.local.json"))
host, d = c["linux_arm64_host"], c.get("linux_arm64_dir", "/var/tmp/compushady-release")
subprocess.run(["scp", "test/test_html.py", host + ":" + d + "/test/"], check=True)
for backend in ("vulkan", "wgpu"):
    print(backend, subprocess.run(["ssh", host, "cd {0}/test && COMPUSHADY_BACKEND={1} timeout 600 venv/bin/python -m unittest test_html 2>&1 | tail -4".format(d, backend)], capture_output=True, text=True).stdout)
EOF
```

Expected: `Ran 9 tests` and `OK` on each (the smoke test of Step 3 left the venv in `<dir>/test`). Failures: record them with the first error, as in Step 3.

- [ ] **Step 6: Android, on the Lenovo tablet**

Build the Rust html GPU tests for Android as stage 4 did (Task 5 of `2026-12-16-compushady-html-stage4-hud.md`), into `R:/cs-html-pkg-android`:

```bash
A="${ANDROID_HOME:-$LOCALAPPDATA/Android/Sdk}"; N="$A/ndk/27.2.12479018/toolchains/llvm/prebuilt/windows-x86_64/bin"
export CARGO_TARGET_DIR=R:/cs-html-pkg-android CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$N/aarch64-linux-android30-clang.cmd" \
  CC_aarch64_linux_android="$N/aarch64-linux-android30-clang.cmd" CXX_aarch64_linux_android="$N/aarch64-linux-android30-clang++.cmd" \
  AR_aarch64_linux_android="$N/llvm-ar.exe" COMPUSHADY_DXC_DOWNLOAD=0
cargo test -j 3 --locked --release --no-run --target aarch64-linux-android -p compushady --no-default-features \
  --features vulkan,html-reference --test html_view --test html_fidelity 2>&1 | grep -E "Executable|error"
adb devices -l
```

Pick the tablet's serial from `adb devices -l` (model `TB336FU`; not the Quest), then:

```bash
S=<tablet-serial>; D=/data/local/tmp/cs-html
adb -s $S shell mkdir -p $D
adb -s $S push <the two executables> "$A/ndk/27.2.12479018/toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" $D/
for t in html_view html_fidelity; do adb -s $S shell "cd $D && chmod +x ./$t-* && LD_LIBRARY_PATH=. COMPUSHADY_HTML_GPU=1 ./$t-* --test-threads=1 2>&1 | tail -3"; done
adb -s $S shell rm -rf $D
```

Expected: `html_view` 11 passed, `html_fidelity` 14 passed. If the tablet is not connected, record that and skip this step (the Android build of Task 1 Step 5 stands).

- [ ] **Step 7: Record the wheels in the spec**

Replace the bullet written by Task 4 Step 4 (`- **Wheels built**: see Task 5 ...`) with the facts from Steps 2 to 6, in this form (the numbers are those measured):

```text
- **Wheels built** (one per platform, December 2026): Windows x64 <a> MB, Linux x86-64
  (`manylinux_2_28`) <b> MB, Linux aarch64 (`manylinux_2_28`, built on a Raspberry Pi 5) <c> MB,
  macOS universal2 <d> MB. Smoke tested with a page on <backends that passed, per platform>;
  `test_html` on the Pi: <result>. Android: the C library builds with HTML pages, and the Rust
  GPU tests pass on <the tablet's GPU, from the test output or `adb shell getprop ro.hardware.egl`>.
```

```bash
git add docs/superpowers/specs/2026-12-15-compushady-html-design.md
git commit -m "html spec: the wheels with HTML pages"
```

- [ ] **Step 8: Clean up**

```bash
rm -rf R:/cs-html-pkg-target R:/cs-html-pkg-android R:/cs-html-pkg-venv R:/cs-html-pkg-wheel
```

Keep `dist/release/<version>/` (the wheels, for the user; not to be uploaded).

---

## After the tasks

- The final review covers the whole branch (`main..html-in-compushady`).
- The memory note on what precedes a first upload of `compushady-html` changes: there is no such package; the licence texts, the metadata and the version bump remain, for the `compushady` wheel.
