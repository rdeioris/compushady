"""Build the Godot extension (crates/compushady-godot) for every platform and pack it as an addon.

    python scripts/release_godot.py build [--ref HEAD] [--only windows,windows-arm64,linux,linux-arm64,macos,android,android-x64,ios]
    python scripts/release_godot.py pack  [--ref HEAD]

Built from a git commit (not the working tree) on the machines of scripts/release.py, with the same
scripts/release.local.json. Several `build` may run at once for different platforms.

  windows, windows-arm64  this machine, which must be Windows; no Visual C++ runtime is needed
  linux, linux-arm64      over ssh, in the manylinux_2_28 images
  macos                   over ssh, one universal library for macOS 11+
  android, android-x64    this machine, with the NDK (ANDROID_NDK_HOME, else the newest of the SDK)
  ios                     over ssh on the Mac: an xcframework for devices and simulators, iOS 14+

`pack` writes dist/release/godot-<version>/compushady-godot-<version>.zip, to unpack into a project.
The version is that of crates/compushady-godot/Cargo.toml: the addon has releases of its own.
"""
import argparse
import glob
import io
import os
import shutil
import sys
import tarfile
import zipfile

import release
from release import ROOT, fetch, log, require, run, send_source, ssh

CRATE = "crates/compushady-godot"
ADDON = "addons/compushady"
NAME = "compushady_godot"
BUILD = os.path.join(ROOT, "build", "release", "godot")
ANDROID_API = 24  # Godot 4's own
IOS_TARGET = "14.0"


def remap(*folders):
    """The panic messages name source files: without this machine's folders (and user)."""
    return ["--remap-path-prefix={0}={1}".format(folder, name) for folder, name in folders]


def unpack(source, name):
    src = os.path.join(BUILD, name, "src")
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        archive.extractall(src)
    return src


def build_here(source, name, target, flags, library, to, env=()):
    src = unpack(source, name)
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(BUILD, name, "target"), **dict(env))
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags + remap((os.path.expanduser("~"), "~"), (src, "compushady")))
    run(["cargo", "build", "--release", "--locked", "--target", target], cwd=os.path.join(src, *CRATE.split("/")), env=env)
    os.makedirs(to, exist_ok=True)
    shutil.copy2(os.path.join(env["CARGO_TARGET_DIR"], target, "release", library), to)


def build_windows(config, source, bin_dir, name="windows"):
    arch, folder = {"windows": ("x86_64", "windows-x64"), "windows-arm64": ("aarch64", "windows-arm64")}[name]
    build_here(source, name, arch + "-pc-windows-msvc", ["-Ctarget-feature=+crt-static"], NAME + ".dll", os.path.join(bin_dir, folder))


def build_android(config, source, bin_dir, name="android"):
    sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or ""
    ndks = glob.glob(os.path.join(sdk, "ndk", "*"))
    ndk = os.environ.get("ANDROID_NDK_HOME") or (max(ndks, key=lambda p: [int(n) for n in os.path.basename(p).split(".")]) if ndks else None)
    if not ndk:
        sys.exit("no NDK: set ANDROID_NDK_HOME or ANDROID_HOME")
    host, end = {"win32": ("windows-x86_64", ".cmd"), "darwin": ("darwin-x86_64", "")}.get(sys.platform, ("linux-x86_64", ""))
    arch, folder = {"android": ("aarch64", "android-arm64"), "android-x64": ("x86_64", "android-x64")}[name]
    clang = os.path.join(ndk, "toolchains", "llvm", "prebuilt", host, "bin", "{0}-linux-android{1}-clang{2}".format(arch, ANDROID_API, end))
    # Android 15 has devices with pages of 16 KB.
    build_here(source, name, arch + "-linux-android", ["-Clink-arg=-Wl,-z,max-page-size=16384"], "lib{0}.so".format(NAME),
               os.path.join(bin_dir, folder), {"CARGO_TARGET_{0}_LINUX_ANDROID_LINKER".format(arch.upper()): clang})


def build_linux(config, source, bin_dir, name="linux"):
    host, remote = require(config, release.LINUX[name]["key"] + "_host"), release.linux_conf(config, name, "dir") + "-godot"
    send_source(host, remote, source, [])
    ssh(host, """
set -e
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/work \\
    -v {remote}:/work -v "$HOME/.rustup:/rustup" -v "$HOME/.cargo:/cargo" \\
    -e RUSTUP_HOME=/rustup -e CARGO_HOME=/cargo -e CARGO_TARGET_DIR=/work/target {jobs} -w /work/src/{crate} \\
    {image} bash -ec 'PATH=/cargo/bin:$PATH cargo build --release --locked'
""".format(remote=remote, crate=CRATE, image=release.linux_conf(config, name, "image"), jobs=jobs_option("-e ")))
    fetch(host, "{0}/target/release/lib{1}.so".format(remote, NAME), os.path.join(bin_dir, release.LINUX[name]["dxc"]))


def jobs_option(before):
    jobs = os.environ.get("CARGO_BUILD_JOBS")
    return before + "CARGO_BUILD_JOBS=" + str(int(jobs)) if jobs else ""


MAC = """
set -e
export PATH="$HOME/.cargo/bin:$PATH" {jobs} {deployment}
export CARGO_TARGET_DIR="$HOME/{remote}/target"
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$HOME=~"
cd "$HOME/{remote}/src/{crate}"
for target in {targets}; do cargo build --release --locked --target $target; done
cd "$CARGO_TARGET_DIR"
OUT="$HOME/{remote}/out"; rm -rf "$OUT"; mkdir -p "$OUT"
"""


def mac_script(config, remote, deployment, targets):
    return MAC.format(remote=remote, crate=CRATE, deployment=deployment, targets=" ".join(targets), jobs=jobs_option(""))


def build_macos(config, source, bin_dir):
    host, remote = require(config, "mac_host"), config["mac_dir"] + "-godot"
    send_source(host, remote, source, [])
    # An own signature is what Apple's processors ask for; its install name is the path it was built at.
    ssh(host, mac_script(config, remote, "MACOSX_DEPLOYMENT_TARGET=" + config["mac_deployment_target"],
                         ["aarch64-apple-darwin", "x86_64-apple-darwin"]) + """
LIB=lib{name}.dylib
lipo -create -output "$OUT/$LIB" aarch64-apple-darwin/release/$LIB x86_64-apple-darwin/release/$LIB
install_name_tool -id @rpath/$LIB "$OUT/$LIB"
codesign --force --sign - "$OUT/$LIB"
""".format(name=NAME))
    fetch(host, "{0}/out/lib{1}.dylib".format(remote, NAME), os.path.join(bin_dir, "macos"))


def build_ios(config, source, bin_dir):
    host, remote = require(config, "mac_host"), config["mac_dir"] + "-godot-ios"
    send_source(host, remote, source, [])
    # Godot looks for a framework of the xcframework's name.
    ssh(host, mac_script(config, remote, "IPHONEOS_DEPLOYMENT_TARGET=" + IOS_TARGET,
                         ["aarch64-apple-ios", "aarch64-apple-ios-sim", "x86_64-apple-ios"]) + """
LIB=lib{name}
for kind in device simulator; do
    F="$OUT/$kind/$LIB.framework"; mkdir -p "$F"
    if [ $kind = device ]; then from="aarch64-apple-ios"; platform=iPhoneOS; else from="aarch64-apple-ios-sim x86_64-apple-ios"; platform=iPhoneSimulator; fi
    lipo -create -output "$F/$LIB" $(for t in $from; do echo $t/release/$LIB.dylib; done)
    install_name_tool -id @rpath/$LIB.framework/$LIB "$F/$LIB"
    cat > "$F/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleExecutable</key><string>$LIB</string>
<key>CFBundleIdentifier</key><string>studio.blitter.compushady-godot</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundleName</key><string>$LIB</string>
<key>CFBundlePackageType</key><string>FMWK</string>
<key>CFBundleShortVersionString</key><string>1.0.0</string>
<key>CFBundleSupportedPlatforms</key><array><string>$platform</string></array>
<key>CFBundleVersion</key><string>1</string>
<key>MinimumOSVersion</key><string>{ios}</string>
</dict></plist>
PLIST
    codesign --force --sign - "$F"
done
xcodebuild -create-xcframework -framework "$OUT/device/$LIB.framework" -framework "$OUT/simulator/$LIB.framework" -output "$OUT/$LIB.xcframework"
cd "$OUT" && COPYFILE_DISABLE=1 tar cf ios.tar $LIB.xcframework
""".format(name=NAME, ios=IOS_TARGET))
    to = os.path.join(bin_dir, "ios")
    shutil.rmtree(to, ignore_errors=True)
    fetch(host, remote + "/out/ios.tar", to)
    with tarfile.open(os.path.join(to, "ios.tar")) as archive:
        archive.extractall(to)
    os.remove(os.path.join(to, "ios.tar"))


BUILDERS = {
    "windows": build_windows,
    "windows-arm64": lambda *args: build_windows(*args, name="windows-arm64"),
    "linux": build_linux,
    "linux-arm64": lambda *args: build_linux(*args, name="linux-arm64"),
    "macos": build_macos,
    "android": build_android,
    "android-x64": lambda *args: build_android(*args, name="android-x64"),
    "ios": build_ios,
}


def pack(source, out, bin_dir, version):
    """The addon as it is in the commit, with every library that its .gdextension names."""
    prefix = "{0}/project/".format(CRATE)
    path = os.path.join(out, "compushady-godot-{0}.zip".format(version))
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        files = {m.name[len(prefix):]: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile() and m.name.startswith(prefix + ADDON + "/")}
        files[ADDON + "/LICENSE"] = archive.extractfile("LICENSE").read()
        files[ADDON + "/README.md"] = archive.extractfile(CRATE + "/README.md").read()
    # git on Windows may have written other line ends.
    files = {name: data.replace(b"\r\n", b"\n") for name, data in files.items()}
    for line in files[ADDON + "/compushady.gdextension"].decode("utf8").splitlines():
        if 'res://' in line:
            library = line.split('"')[1].split("/bin/")[1]
            if not os.path.exists(os.path.join(bin_dir, library)):
                sys.exit("no {0}: build that platform first".format(library))
    for folder, _, names in os.walk(bin_dir):
        for name in names:
            full = os.path.join(folder, name)
            with open(full, "rb") as f:
                files["{0}/bin/{1}".format(ADDON, os.path.relpath(full, bin_dir).replace(os.sep, "/"))] = f.read()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
            print("  {0:10} {1}".format(len(files[name]), name))
    log("packed {0} ({1:.1f} MB)".format(path, os.path.getsize(path) / 1e6))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "pack"))
    parser.add_argument("--ref", default="HEAD", help="git commit/tag (default HEAD)")
    parser.add_argument("--only", type=lambda s: [p for p in s.split(",") if p], default=list(BUILDERS), help="comma separated subset of " + ",".join(BUILDERS))
    args = parser.parse_args()
    for name in args.only:
        if name not in BUILDERS:
            sys.exit("unknown platform {0!r}".format(name))
    if sys.platform != "win32" and any(name.startswith("windows") for name in args.only) and args.command == "build":
        sys.exit("the Windows libraries are built on this machine, which must be Windows")
    source, _ = release.source_archive(args.ref, False)
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        version, _ = release.version_of(archive.extractfile(CRATE + "/Cargo.toml").read().decode("utf8"))
    log("compushady-godot", version)
    out = release.dist_dir("godot-" + version)
    bin_dir = os.path.join(out, "godot-bin")
    os.makedirs(bin_dir, exist_ok=True)
    if args.command == "pack":
        pack(source, out, bin_dir, version)
        return
    config = release.load_config()
    for name in args.only:
        log("building", name)
        BUILDERS[name](config, source, bin_dir)
        log("built", name)


if __name__ == "__main__":
    main()
