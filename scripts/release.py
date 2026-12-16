"""Build, test and publish a compushady release from local machines (no CI).

Wheels are built from a git commit (not the working tree):
  windows  on this machine (must be Windows)
  linux        over ssh, inside a manylinux Docker image, repaired with auditwheel
  linux-arm64  the same, on an aarch64 host (a Raspberry Pi 5 works)
  macos        over ssh, one universal2 wheel (arm64 + x86_64 lipo'd)

    python scripts/release.py dxc     [--only linux,linux-arm64,macos]   (once per DXC version)
    python scripts/release.py build   [--ref HEAD] [--only windows,linux,linux-arm64,macos] [--allow-dirty]
                                      [--packages compushady,compushady_html]
    python scripts/release.py test    [--only ...]
    python scripts/release.py publish --pypi testpypi|pypi
    python scripts/release.py publish --crate [--dry-run]

Two wheels per platform: compushady, and compushady_html (the native library built with HTML
pages, what `pip install compushady[html]` adds; it needs Rust 1.96 on the build host).
Wheels land in dist/release/<version>/. The hosts come from scripts/release.local.json
(gitignored; see DEFAULT_CONFIG for the keys). Publishing uses your own credentials:
~/.pypirc or TWINE_* variables for twine, `cargo login` for crates.io.
"""
import argparse
import glob
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "scripts", "release.local.json")
BUILD = os.path.join(ROOT, "build", "release")
PLATFORMS = ("windows", "linux", "linux-arm64", "macos")
# Wheel name: (cargo arguments of its native library, COMPUSHADY_PACKAGE of its setup.py).
PACKAGES = {"compushady": ("", ""), "compushady_html": ("--features html", "html")}

DEFAULT_CONFIG = {
    # Windows (this machine)
    "windows_build_python": ["py", "-3.6"],  # needs setuptools + wheel; 3.6 proves old-Python builds
    "windows_test_pythons": [["py", "-3.6"], ["py", "-3.14"]],
    "windows_backends": ["d3d12", "vulkan", "wgpu"],
    # Linux build host (needs docker and a rustup toolchain in ~/.rustup, ~/.cargo)
    "linux_host": None,  # user@host
    "linux_dir": "/var/tmp/compushady-release",
    "linux_image": "quay.io/pypa/manylinux_2_28_x86_64:latest",
    # None: manylinux_2_28 with the DXC from `release.py dxc` (built in linux_image),
    # else manylinux_2_38 (Microsoft's prebuilt libdxcompiler.so needs glibc 2.38)
    "linux_plat": None,
    "linux_dxc_jobs": 12,
    "linux_build_python": "python3",  # on the host, needs setuptools + wheel
    "linux_test_python": "python3",
    "linux_backends": ["vulkan", "wgpu"],
    # Linux aarch64 build host, the same as above (always our DXC build: Microsoft ships none)
    "linux_arm64_host": None,  # user@host
    "linux_arm64_dir": "/var/tmp/compushady-release",
    "linux_arm64_image": "quay.io/pypa/manylinux_2_28_aarch64:latest",
    "linux_arm64_dxc_jobs": 4,  # a Raspberry Pi 5 (8 GB) builds DXC in about 40 minutes
    "linux_arm64_build_python": "python3",
    "linux_arm64_test_python": "python3",
    "linux_arm64_backends": ["vulkan", "wgpu"],
    # macOS build host (needs rustup targets aarch64-apple-darwin and x86_64-apple-darwin)
    "mac_host": None,  # user@host
    "mac_dir": "compushady-release",  # relative to the remote home
    "mac_build_python": "python3",  # needs setuptools + wheel
    "mac_test_python": "python3",
    "mac_dxc_dir": None,  # remote dir with a universal libdxcompiler.dylib; None: `release.py dxc` output
    "mac_cmake": "/Applications/CMake.app/Contents/bin/cmake",
    "mac_dxc_jobs": 12,
    "mac_deployment_target": "11.0",
    "mac_backends": ["metal", "wgpu", "vulkan"],
    # ~/.pypirc section twine uploads with, per --pypi target
    "pypi_repositories": {"testpypi": "testpypi", "pypi": "pypi"},
}


def log(*args):
    print("==>", *args, flush=True)


def run(cmd, **kwargs):
    print("  $", cmd if isinstance(cmd, str) else " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.check_call(cmd, **kwargs)


def output(cmd, **kwargs):
    return subprocess.check_output(cmd, cwd=ROOT, **kwargs).decode("utf8").strip()


def load_config():
    config = dict(DEFAULT_CONFIG)
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf8") as f:
            config.update(json.load(f))
    return config


def require(config, key):
    if not config.get(key):
        sys.exit("set {0!r} in {1}".format(key, CONFIG_PATH))
    return config[key]


def version_of(cargo_toml):
    cargo = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, re.M).group(1)
    pep440 = re.sub(r"-alpha\.?", "a", re.sub(r"-beta\.?", "b", re.sub(r"-rc\.?", "rc", cargo)))
    return cargo, pep440


def current_version():
    with open(os.path.join(ROOT, "Cargo.toml"), encoding="utf8") as f:
        return version_of(f.read())


def dist_dir(pep440):
    return os.path.join(ROOT, "dist", "release", pep440)


# ---- source --------------------------------------------------------------------------------


def source_archive(ref, allow_dirty):
    """A tar of the commit `ref` (with --allow-dirty and ref HEAD: the tracked working tree)."""
    dirty = output(["git", "status", "--porcelain", "--untracked-files=no"])
    commit = output(["git", "rev-parse", ref])
    if dirty and ref == "HEAD":
        if not allow_dirty:
            sys.exit("the working tree has uncommitted changes (commit them, or pass --allow-dirty)")
        commit = output(["git", "stash", "create"]) or commit
        log("building uncommitted tracked changes (stash commit {0})".format(commit[:10]))
    data = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        cargo, pep440 = version_of(archive.extractfile("Cargo.toml").read().decode("utf8"))
    log("source {0} ({1}), version {2} / {3}".format(ref, commit[:10], cargo, pep440))
    return data, pep440


def dir_tar(local_dir, arcname):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        archive.add(local_dir, arcname=arcname)
    return buffer.getvalue()


def ssh(host, script, stdin=None):
    """Run a bash script on `host` (the script is sent on stdin unless `stdin` is data)."""
    if stdin is None:
        print("  $ ssh {0} bash -s <<EOF\n{1}\nEOF".format(host, script.strip()), flush=True)
        subprocess.run(["ssh", host, "bash -s"], input=script.encode("utf8"), check=True)
    else:
        print("  $ ssh {0} {1} < ({2} bytes)".format(host, script, len(stdin)), flush=True)
        subprocess.run(["ssh", host, script], input=stdin, check=True)


def fetch(host, remote_glob, local_dir):
    os.makedirs(local_dir, exist_ok=True)
    run(["scp", "{0}:{1}".format(host, remote_glob), local_dir])


def send_source(host, remote_dir, source, extra_dirs):
    ssh(host, "set -e; rm -rf {0}/src; mkdir -p {0}/src".format(remote_dir))
    ssh(host, "tar xf - -C {0}/src".format(remote_dir), stdin=source)
    for local, arcname in extra_dirs:
        ssh(host, "tar xf - -C {0}/src".format(remote_dir), stdin=dir_tar(local, arcname))


# ---- build ---------------------------------------------------------------------------------


def build_windows(config, source, out, packages):
    if sys.platform != "win32":
        sys.exit("the windows wheel is built on this machine, which must be Windows")
    src = os.path.join(BUILD, "windows", "src")
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        archive.extractall(src)
    dxc = os.path.join(ROOT, "third_party", "dxc", "windows-x64")
    if not os.path.isfile(os.path.join(dxc, "dxcompiler.dll")):
        sys.exit("no DXC in {0}: run python scripts/fetch_dxc.py windows-x64".format(dxc))
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(BUILD, "windows", "target"))
    native = os.path.join(env["CARGO_TARGET_DIR"], "release", "compushady_native.dll")
    env.update(COMPUSHADY_NATIVE_LIB=native, COMPUSHADY_DXC_DIR=dxc)
    wheels = os.path.join(BUILD, "windows", "wheels")
    shutil.rmtree(wheels, ignore_errors=True)
    # Both builds write the same file: each is packaged before the next.
    for package in packages:
        features, variant = PACKAGES[package]
        run(["cargo", "build", "--release", "--locked", "-p", "compushady-capi"] + features.split(), cwd=src, env=env)
        run(config["windows_build_python"] + ["setup.py", "-q", "bdist_wheel", "-d", wheels], cwd=src,
            env=dict(env, COMPUSHADY_PACKAGE=variant))
    for wheel in glob.glob(os.path.join(wheels, "*.whl")):
        shutil.copy(wheel, out)
        log("built", os.path.basename(wheel))


# The Linux platforms: config key prefix, machine, and DXC folder name (third_party/dxc/<dxc>).
LINUX = {
    "linux": {"key": "linux", "arch": "x86_64", "dxc": "linux-x64"},
    "linux-arm64": {"key": "linux_arm64", "arch": "aarch64", "dxc": "linux-arm64"},
}


def linux_conf(config, name, setting):
    return config[LINUX[name]["key"] + "_" + setting]


def dxc_manylinux(name):
    return os.path.join(ROOT, "third_party", "dxc", LINUX[name]["dxc"] + "-manylinux")


def linux_dxc(config, name):
    """(local DXC dir, wheel platform): our manylinux DXC build if there is one."""
    arch = LINUX[name]["arch"]
    if os.path.isfile(os.path.join(dxc_manylinux(name), "libdxcompiler.so")):
        return dxc_manylinux(name), config.get(LINUX[name]["key"] + "_plat") or "manylinux_2_28_" + arch
    if name != "linux":
        sys.exit("no DXC for {0}: run python scripts/release.py dxc --only {0}".format(name))
    dxc = os.path.join(ROOT, "third_party", "dxc", "linux-x64")
    if not os.path.isfile(os.path.join(dxc, "libdxcompiler.so")):
        sys.exit("no Linux DXC: run python scripts/release.py dxc --only linux (or scripts/fetch_dxc.py linux-x64)")
    log("warning: Microsoft's prebuilt DXC needs glibc 2.38; run `release.py dxc --only linux` for manylinux_2_28")
    return dxc, config["linux_plat"] or "manylinux_2_38_x86_64"


def build_linux(config, source, out, packages, name="linux"):
    host, remote = require(config, LINUX[name]["key"] + "_host"), linux_conf(config, name, "dir")
    dxc, plat = linux_dxc(config, name)
    send_source(host, remote, source, [(dxc, "third_party/dxc/linux")])
    # Only the native library needs the image's old glibc; rustup's toolchains run on glibc >= 2.17,
    # so the host's own toolchain works in there. Packaging is pure Python and runs on the host
    # (the image's interpreters have no setuptools), then auditwheel checks/retags in the image.
    docker = """docker run --rm --user "$(id -u):$(id -g)" -e HOME=/work \
    -v {remote}:/work -v "$HOME/.rustup:/rustup" -v "$HOME/.cargo:/cargo" \
    -e RUSTUP_HOME=/rustup -e CARGO_HOME=/cargo -e CARGO_TARGET_DIR=/work/target -w /work/src \
    {image}""".format(remote=remote, image=linux_conf(config, name, "image"))
    # Both builds write the same file: each is packaged before the next.
    for package in packages:
        features, variant = PACKAGES[package]
        ssh(host, """
set -e
{docker} bash -ec 'PATH=/cargo/bin:$PATH cargo build --release --locked -p compushady-capi {features}'
cd {remote}/src
rm -rf {remote}/raw {remote}/wheels
COMPUSHADY_NATIVE_LIB={remote}/target/release/libcompushady_native.so \
COMPUSHADY_DXC_DIR={remote}/src/third_party/dxc/linux COMPUSHADY_PACKAGE={variant} \
    {python} setup.py -q bdist_wheel -d {remote}/raw
{docker} bash -ec 'auditwheel show /work/raw/*.whl && auditwheel repair --plat {plat} -w /work/wheels /work/raw/*.whl'
""".format(docker=docker, remote=remote, python=linux_conf(config, name, "build_python"), plat=plat,
           features=features, variant=variant))
        fetch(host, remote + "/wheels/*.whl", out)


def build_macos(config, source, out, packages):
    host, remote = require(config, "mac_host"), config["mac_dir"]
    dxc = config["mac_dxc_dir"] or mac_dxc_out(config)
    send_source(host, remote, source, [])
    for package in packages:
        build_macos_package(config, out, host, remote, dxc, *PACKAGES[package])


def build_macos_package(config, out, host, remote, dxc, features, variant):
    ssh(host, """
set -e
export PATH="$HOME/.cargo/bin:$PATH" MACOSX_DEPLOYMENT_TARGET={target}
export CARGO_TARGET_DIR="$HOME/{remote}/target"
cd "$HOME/{remote}/src"
for arch in aarch64 x86_64; do
    cargo build --release --locked -p compushady-capi {features} --target $arch-apple-darwin
done
lipo -create -output "$HOME/{remote}/libcompushady_native.dylib" \\
    "$CARGO_TARGET_DIR"/aarch64-apple-darwin/release/libcompushady_native.dylib \\
    "$CARGO_TARGET_DIR"/x86_64-apple-darwin/release/libcompushady_native.dylib
DXC={dxc}
case "$DXC" in /*) ;; *) DXC="$HOME/$DXC" ;; esac
for arch in arm64 x86_64; do
    lipo "$DXC/libdxcompiler.dylib" -verify_arch $arch || {{ echo "DXC in $DXC has no $arch slice"; exit 1; }}
done
ls "$DXC" | grep -qi -e '^licen[cs]e' || echo "warning: no DXC license files in $DXC"
rm -rf "$HOME/{remote}/wheels"
PY={python}
case "$PY" in /*) ;; */*) PY="$HOME/$PY" ;; esac  # a relative path is relative to the home
COMPUSHADY_NATIVE_LIB="$HOME/{remote}/libcompushady_native.dylib" COMPUSHADY_DXC_DIR="$DXC" \\
COMPUSHADY_WHEEL_PLAT=macosx_{plat_target}_universal2 COMPUSHADY_PACKAGE={variant} \\
    "$PY" setup.py -q bdist_wheel -d "$HOME/{remote}/wheels"
""".format(target=config["mac_deployment_target"], plat_target=config["mac_deployment_target"].replace(".", "_"),
           remote=remote, dxc=shlex.quote(dxc), python=shlex.quote(config["mac_build_python"]),
           features=features, variant=variant))
    fetch(host, remote + "/wheels/*.whl", out)


def command_build(args, config):
    source, pep440 = source_archive(args.ref, args.allow_dirty)
    out = dist_dir(pep440)
    os.makedirs(out, exist_ok=True)
    for name in args.only:
        log("building", name)
        for package in args.packages:
            for old in wheels_of(out, package, name):
                os.remove(old)
        BUILDERS[name](config, source, out, args.packages)
    log("wheels in", out)
    for wheel in sorted(os.listdir(out)):
        print("  ", wheel)


def dxc_version():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from fetch_dxc import VERSION

    return VERSION


DXC_CLONE = """
if [ "$(cat src/.compushady-tag 2>/dev/null)" != "{tag}" ]; then
    rm -rf src build
    git clone -q --depth 1 --branch {tag} --recurse-submodules --shallow-submodules \
        https://github.com/microsoft/DirectXShaderCompiler.git src
    echo {tag} > src/.compushady-tag
fi
"""
DXC_CMAKE_OPTIONS = ("-C src/cmake/caches/PredefinedParams.cmake -DCMAKE_BUILD_TYPE=Release "
                     "-DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DHLSL_INCLUDE_TESTS=OFF "
                     "-DSPIRV_BUILD_TESTS=OFF -DLLVM_INCLUDE_TESTS=OFF")


def dxc_linux(config, name="linux"):
    """DXC built inside the manylinux image, so it needs only that image's glibc; fetched to third_party."""
    VERSION = dxc_version()
    host, remote = require(config, LINUX[name]["key"] + "_host"), linux_conf(config, name, "dir") + "/dxc"
    image = linux_conf(config, name, "image")
    ssh(host, """
set -e
mkdir -p {remote}
cd {remote}
{clone}
# Clang, as Microsoft builds it: the image's GCC 14 miscompiles DXC (2026-12-16, v1.9.2609:
# Texture2D<float4> declared as u32 in DXIL, so every Sample failed validation). The
# container runs as root to install it, then gives the files back.
cat > build.sh <<'BUILD'
set -e
cd /work
dnf install -y -q clang lld > dnf.log 2>&1 || {{ tail -20 dnf.log; exit 1; }}
cmake -S src -B build-clang {options} -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DLLVM_USE_LINKER=lld > configure.log 2>&1 || {{ tail -40 configure.log; exit 1; }}
make -C build-clang -j{jobs} {targets} > make.log 2>&1 || {{ grep -m5 -A5 " error" make.log; tail -20 make.log; exit 1; }}
rm -rf out && mkdir out
for lib in {libs}; do strip -o out/$lib build-clang/lib/$lib; done
cp src/LICENSE.TXT out/LICENSE-LLVM.txt
cp src/ThirdPartyNotices.txt out/LICENSE-ThirdPartyNotices.txt
echo {tag} > out/VERSION
chown -R "$OWNER" /work
BUILD
docker run --rm -e OWNER="$(id -u):$(id -g)" -v "$PWD:/work" {image} bash /work/build.sh
ls -la out
""".format(remote=remote, tag=VERSION, image=image, jobs=linux_conf(config, name, "dxc_jobs"),
           targets=" ".join(DXC_TARGETS), libs=" ".join(DXC_LIBS), options=DXC_CMAKE_OPTIONS,
           clone=DXC_CLONE.format(tag=VERSION)))
    shutil.rmtree(dxc_manylinux(name), ignore_errors=True)
    fetch(host, remote + "/out/*", dxc_manylinux(name))
    log("DXC", VERSION, "for", image, "->", dxc_manylinux(name))


def mac_dxc_out(config):
    return config["mac_dir"] + "/dxc/out"


def dxc_macos(config):
    """Universal (arm64 + x86_64) DXC built on the Mac; it stays there for the wheel builds."""
    VERSION = dxc_version()
    host, remote = require(config, "mac_host"), config["mac_dir"] + "/dxc"
    ssh(host, """
set -e
mkdir -p {remote}
cd {remote}
{clone}
{cmake} -S src -B build {options} -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET={target} > configure.log 2>&1 || {{ tail -40 configure.log; exit 1; }}
make -C build -j{jobs} {targets} > make.log 2>&1 || {{ grep -m5 -A5 " error" make.log; tail -20 make.log; exit 1; }}
rm -rf out && mkdir out
cp build/lib/libdxcompiler.dylib out/ && strip -x out/libdxcompiler.dylib
cp src/LICENSE.TXT out/LICENSE-LLVM.txt
cp src/ThirdPartyNotices.txt out/LICENSE-ThirdPartyNotices.txt
echo {tag} > out/VERSION
lipo -info out/libdxcompiler.dylib
ls -la out
""".format(remote=remote, tag=VERSION, clone=DXC_CLONE.format(tag=VERSION), cmake=config["mac_cmake"],
           options=DXC_CMAKE_OPTIONS, target=config["mac_deployment_target"], jobs=config["mac_dxc_jobs"],
           targets=" ".join(DXC_TARGETS)))
    log("DXC", VERSION, "universal ->", host + ":" + mac_dxc_out(config))


def command_dxc(args, config):
    for name in args.only:
        if name == "windows":
            sys.exit("Windows uses the official DXC release (scripts/fetch_dxc.py)")
        log("building DXC for", name)
        if name in LINUX:
            dxc_linux(config, name)
        else:
            dxc_macos(config)


# ---- test ----------------------------------------------------------------------------------


def wheels_of(directory, package, name):
    return glob.glob(os.path.join(directory, package + "-*" + WHEEL_SUFFIX[name]))


def wheels_for(name, pep440):
    """The compushady wheel, then the compushady_html one if it was built."""
    out = dist_dir(pep440)
    if not wheels_of(out, "compushady", name):
        sys.exit("no {0} wheel in {1}: run build first".format(name, out))
    if not wheels_of(out, "compushady_html", name):
        log("no compushady_html wheel for", name + ": HTML pages are not tested")
    return [w for package in PACKAGES for w in wheels_of(out, package, name)[:1]]


def test_windows(config, wheels):
    smoke = os.path.join(ROOT, "scripts", "release_smoke.py")
    for python in config["windows_test_pythons"]:
        tag = "".join(c for c in "-".join(python) if c.isalnum() or c == ".")
        venv = os.path.join(BUILD, "windows", "venv-" + tag)
        shutil.rmtree(venv, ignore_errors=True)
        run(python + ["-m", "venv", venv])
        exe = os.path.join(venv, "Scripts", "python.exe")
        run([exe, "-m", "pip", "install", "-q", "--no-index"] + wheels)
        # run from the venv, away from the sources in python/
        run([exe, smoke] + config["windows_backends"], cwd=venv)


def remote_test(host, remote, python, backends, wheels):
    smoke = os.path.join(ROOT, "scripts", "release_smoke.py")
    ssh(host, "set -e; rm -rf {0}/test; mkdir -p {0}/test".format(remote))
    run(["scp"] + wheels + [smoke, "{0}:{1}/test/".format(host, remote)])
    ssh(host, """
set -e
PY={python}
case "$PY" in /*) ;; */*) PY="$HOME/$PY" ;; esac
cd {remote}/test
"$PY" -m venv venv
venv/bin/python -m pip install -q --no-index {wheels}
venv/bin/python release_smoke.py {backends}
""".format(remote=remote, python=shlex.quote(python), wheels=" ".join(shlex.quote(os.path.basename(w)) for w in wheels), backends=" ".join(backends)))


def test_linux(config, wheels, name="linux"):
    remote_test(require(config, LINUX[name]["key"] + "_host"), linux_conf(config, name, "dir"),
                linux_conf(config, name, "test_python"), linux_conf(config, name, "backends"), wheels)


def test_macos(config, wheels):
    remote_test(require(config, "mac_host"), config["mac_dir"], config["mac_test_python"],
                config["mac_backends"], wheels)


def command_test(args, config):
    _, pep440 = current_version()
    failed = []
    for name in args.only:
        log("testing", name)
        try:
            TESTERS[name](config, wheels_for(name, pep440))
        except subprocess.CalledProcessError as e:
            print(e)
            failed.append(name)
    if failed:
        sys.exit("FAILED: " + ", ".join(failed))
    log("all smoke tests passed")


# ---- publish -------------------------------------------------------------------------------


def confirm(what):
    _, pep440 = current_version()
    answer = input("About to {0}. Type the version ({1}) to continue: ".format(what, pep440))
    if answer.strip() != pep440:
        sys.exit("aborted")


def command_publish(args, config):
    cargo, pep440 = current_version()
    if not args.pypi and not args.crate:
        sys.exit("pass --pypi testpypi|pypi and/or --crate")
    if args.pypi:
        wheels = sorted(glob.glob(os.path.join(dist_dir(pep440), "*.whl")))
        missing = [package + " " + name for package in PACKAGES for name in PLATFORMS
                   if not wheels_of(dist_dir(pep440), package, name)]
        if missing and not args.allow_missing:
            sys.exit("no wheel for {0} (build it, or pass --allow-missing)".format(", ".join(missing)))
        if missing:
            log("no wheel for {0}: going on (--allow-missing)".format(", ".join(missing)))
        run([sys.executable, "-m", "twine", "check"] + wheels)
        if not args.dry_run:
            repository = config["pypi_repositories"].get(args.pypi, args.pypi)
            confirm("upload {0} wheels to {1} (~/.pypirc [{2}])".format(len(wheels), args.pypi, repository))
            run([sys.executable, "-m", "twine", "upload", "--repository", repository] + wheels)
    if args.crate:
        if output(["git", "status", "--porcelain", "--untracked-files=no"]):
            sys.exit("commit your changes before publishing the crate")
        command = ["cargo", "publish", "--locked", "-p", "compushady"]
        if args.dry_run:
            run(command + ["--dry-run"], cwd=ROOT)
        else:
            confirm("publish crate compushady {0} to crates.io (permanent)".format(cargo))
            run(command, cwd=ROOT)


# ---- main ----------------------------------------------------------------------------------

DXC_TARGETS = ["dxcompiler"]
DXC_LIBS = ["libdxcompiler.so"]
WHEEL_SUFFIX = {"windows": "-win_amd64.whl", "linux": "_x86_64.whl", "linux-arm64": "_aarch64.whl",
                "macos": "_universal2.whl"}
BUILDERS = {"windows": build_windows, "linux": build_linux, "macos": build_macos,
            "linux-arm64": lambda config, source, out, packages: build_linux(config, source, out, packages, "linux-arm64")}
TESTERS = {"windows": test_windows, "linux": test_linux, "macos": test_macos,
           "linux-arm64": lambda config, wheels: test_linux(config, wheels, "linux-arm64")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    only = dict(type=lambda s: [p for p in s.split(",") if p], default=list(PLATFORMS),
                help="comma separated subset of " + ",".join(PLATFORMS))
    p = sub.add_parser("build", help="build the wheels")
    p.add_argument("--ref", default="HEAD", help="git commit/tag to build (default HEAD)")
    p.add_argument("--only", **only)
    p.add_argument("--allow-dirty", action="store_true", help="with --ref HEAD, include uncommitted tracked changes")
    p.add_argument("--packages", type=only["type"], default=list(PACKAGES), help="comma separated subset of " + ",".join(PACKAGES))
    p = sub.add_parser("dxc", help="build DXC from source (Linux: in the manylinux image; macOS: universal)")
    p.add_argument("--only", type=only["type"], default=["linux", "linux-arm64", "macos"], help="linux,linux-arm64,macos")
    p = sub.add_parser("test", help="install each wheel in a fresh venv and smoke test it")
    p.add_argument("--only", **only)
    p = sub.add_parser("publish", help="upload the wheels and/or the crate")
    p.add_argument("--pypi", choices=("testpypi", "pypi"))
    p.add_argument("--crate", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-missing", action="store_true", help="upload even if a platform wheel is missing")
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    config = load_config()
    for name in getattr(args, "only", []):
        if name not in PLATFORMS:
            sys.exit("unknown platform {0!r}".format(name))
    for package in getattr(args, "packages", []):
        if package not in PACKAGES:
            sys.exit("unknown package {0!r}".format(package))
    {"build": command_build, "dxc": command_dxc, "test": command_test,
     "publish": command_publish}[args.command](args, config)


if __name__ == "__main__":
    main()
