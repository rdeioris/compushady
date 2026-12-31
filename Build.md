# Notes for building third party libraries

## DirectXCompiler universal library on Mac

```/Applications/CMake.app/Contents/bin/cmake .. -DCMAKE_BUILD_TYPE=Release -C ../cmake/caches/PredefinedParams.cmake -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"```

## compushady-naga universal library on Mac

```
cargo build --target=aarch64-apple-darwin --release
cargo build --target=x86_64-apple-darwin --release
lipo -create -output libcompushady_naga.dylib target/aarch64-apple-darwin/release/libcompushady_naga.dylib target/x86_64-apple-darwin/release/libcompushady_naga.dylib
```

## Linux builds

Ubuntu 18 with gcc-8 has been choosen as the building system

Ensure to set gcc-8/g++-8 as the default build system:

```sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-8 800 --slave /usr/bin/g++ g++ /usr/bin/g++-8```

## DirectXCompiler Android cross-build

```
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -C ../cmake/caches/PredefinedParams.cmake  -DCMAKE_CXX_COMPILER=<ndk_toolchain>/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++ -DCMAKE_C_COMPILER=<ndk_toolchain>/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang
make
```

Note: you will get errors about llvm-strip and clang-strip (they need to be executed on the building machine, but they get compiled for android), you need to have a build of them for your native platform and just substitute the android ones with them.


## Releasing (local machines, no CI)

`scripts/release.py` builds the wheels from a git commit on four machines and smoke tests them, one
wheel per machine. The native library has HTML pages and ONNX models (the `html` and `onnx` features of
`compushady-capi`, on by default); the first needs Rust 1.96 on every build host:

* Windows: this machine (`py -3.6` builds, so old-Python builds keep working)
* Linux x86_64: over ssh, native library built in the manylinux Docker image, checked with
  `auditwheel`
* Linux aarch64 (`linux-arm64`): the same on an aarch64 host with Docker (a Raspberry Pi 5 works);
  its build Python needs setuptools and wheel, so point `linux_arm64_build_python` at a venv if
  the system one has none
* macOS: over ssh, one `universal2` wheel (arm64 + x86_64 lipo'd)

`compushady-capi` (a default workspace member) needs Rust 1.96 because of HTML pages, so a plain
`cargo build` at the workspace root does too; `cargo build -p compushady` alone needs 1.88;
`cargo build -p compushady-capi --no-default-features` builds the library without HTML pages and
without ONNX models (it still declares 1.96: use `--ignore-rust-version` with an older Rust).

Put the hosts in `scripts/release.local.json` (gitignored, keys in `DEFAULT_CONFIG`), then:

```
python scripts/fetch_dxc.py windows-x64      # official DXC release for the Windows wheel
python scripts/release.py dxc                # once per DXC version: Linux x86_64 + aarch64 (manylinux images) + macOS (universal)
python scripts/release.py build              # --ref v1.0.0a1, --only linux, --allow-dirty
python scripts/release.py test               # fresh venv per wheel, compute dispatch per backend
python scripts/release.py publish --pypi testpypi
python scripts/release.py publish --pypi pypi
python scripts/release.py publish --crate --dry-run
python scripts/release.py publish --crate
```

Wheels go to `dist/release/<version>/`. Uploads use your own credentials (`~/.pypirc` or
`TWINE_*` for twine, `cargo login` for crates.io) and ask you to type the version first.
`release.py dxc` builds DXC (the tag pinned in `scripts/fetch_dxc.py`) from source: on Linux
inside the manylinux_2_28 image, so the wheel is `manylinux_2_28` (Microsoft's prebuilt
`libdxcompiler.so` would need glibc 2.38, and there is none for aarch64); on macOS as a universal library for macOS 11+, which
stays on the Mac in `<mac_dir>/dxc/out`. Both ship with their license files.

## Godot extension

`scripts/release_godot.py` builds `crates/compushady-godot` for Windows, Linux, macOS, Android and iOS
from a git commit, on the machines above and with the same `scripts/release.local.json`; Android
needs the NDK on this machine, iOS needs Xcode on the Mac:

```
python scripts/release_godot.py build        # --ref v1.0.0a1, --only macos,ios
python scripts/release_godot.py pack         # dist/release/godot-<version>/compushady-godot-<version>.zip
```

The addon has its own version, in `crates/compushady-godot/Cargo.toml`, and its own GitHub releases, with
tags like `godot-v1.0.0-alpha.6`.

After a change of its Cargo.lock run `python scripts/licenses.py`: the zip carries the licence texts.

## Browser tests

`scripts/test_web.py` runs the browser tests in headless Chrome, downloading a pinned Chrome for
Testing and its chromedriver into `third_party/chrome-for-testing/` the first time:

- `rust`: `crates/compushady/tests/portable`, built for wasm32 and run by `wasm-bindgen-test-runner`.
  The same tests are ordinary `cargo test --test portable` tests natively, on every backend
  (`COMPUSHADY_TEST_BACKEND` picks one). Write them with `portable_test!`: an async body over
  one device, with `readback_async` instead of `readback`.
- `js`: the npm package's `js/test/index.html`, driven over WebDriver. `--filter` picks tests by a part
  of their name; `--onnx-models` and `--onnx-cases` add the models and the conformance cases that
  `scripts/onnx_models.py` and `scripts/onnx_conformance.py` wrote (use `--release` with them: a debug
  build is slow).

```sh
python scripts/test_web.py --adapter swiftshader   # on the CPU: no GPU needed, slow
python scripts/test_web.py --adapter gpu           # Dawn on the machine's GPU (Vulkan on Linux, no display needed)
python scripts/test_web.py --layer rust -- buffer::  # one layer, a wasm-bindgen-test-runner filter
```

It needs the `wasm32-unknown-unknown` target, `cargo install wasm-bindgen-cli --version <the
wasm-bindgen version in Cargo.lock>`, Node.js (the js layer builds the package) and, outside
Windows, `unzip`. The js layer prints the adapter the browser chose (`google / swiftshader` on
the CPU).

The ONNX files come from two scripts, which take the directory to write. The first downloads the models
and needs `numpy` and `onnxruntime`; the second needs `numpy` and `onnx` (1.24.0 was used):

```sh
python scripts/onnx_models.py third_party/onnx-models
python scripts/onnx_conformance.py third_party/onnx-cases
```

Safari suspends a page about 10 seconds after it is hidden, as it is while the Mac's screen is locked:
run long tests there in parts:

```sh
python scripts/test_web.py --browser safari --layer js --release --onnx-models third_party/onnx-models --filter "onnx model"
python scripts/test_web.py --browser safari --layer js --release --onnx-cases third_party/onnx-cases --filter "onnx conformance"
```

## DXC archives for the crate's `dxc-download` feature

`crates/compushady/build.rs` downloads `dxc-<version>-<platform>.tar.gz` from the GitHub release
`dxc-<release>` (`RELEASE`: the version, plus `-N` for a rebuild of it) and checks the SHA-256 digests pinned in it. Each archive is flat: the libraries
plus their license files and `VERSION`.

* `windows-x64`, `windows-arm64`: `python scripts/fetch_dxc.py windows-x64 windows-arm64`, then
  pack `third_party/dxc/<platform>/` (Microsoft's official `dxcompiler.dll` + `dxil.dll`)
* `linux-x64`: the manylinux_2_28 build (Clang: the image's GCC 14 miscompiles DXC) from `python scripts/release.py dxc --only linux`
* `linux-arm64`: the manylinux_2_28 build from `python scripts/release.py dxc --only linux-arm64`
* `macos-universal`: the universal build from `python scripts/release.py dxc --only macos`

```
tar -czf dxc-v1.9.2609-<platform>.tar.gz -C <folder> .
sha256sum dxc-v1.9.2609-*.tar.gz
gh release create dxc-v1.9.2609-1 dxc-v1.9.2609-*.tar.gz
```

When the DXC version changes, upload a new release and update `VERSION`, `RELEASE` and `ARCHIVES`
in `build.rs`. To replace an archive of the same version, publish all of them again as
`dxc-<version>-<N+1>` and bump `RELEASE`: a release already pinned by a published crate keeps its files. `COMPUSHADY_DXC_DOWNLOAD_URL=file:///path/to/archives` tests them before uploading.
