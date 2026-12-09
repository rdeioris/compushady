"""Build, package and (optionally) install the compushady Android Mandelbrot app.

Needs: Rust with the aarch64-linux-android target, the Android SDK (build-tools + a platform)
and the NDK. Paths come from ANDROID_HOME/ANDROID_SDK_ROOT and ANDROID_NDK_HOME (newest
installed versions are picked otherwise). The APK is signed with the SDK debug keystore.

    python build_apk.py [--utils] [--install] [--run]

--utils builds the variant on compushady::utils (App::run).
"""
import glob
import os
import platform
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TARGET = "aarch64-linux-android"
API = 30
PACKAGE = "io.github.rdeioris.compushady.mandelbrot"


def newest(pattern):
    found = sorted(glob.glob(pattern), key=lambda p: [int(x) if x.isdigit() else x for x in os.path.basename(p).replace("-", ".").split(".")])
    if not found:
        sys.exit("not found: " + pattern)
    return found[-1]


def sdk_root():
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(var):
            return os.environ[var]
    if platform.system() == "Windows":
        return os.path.join(os.environ["LOCALAPPDATA"], "Android", "Sdk")
    if platform.system() == "Darwin":
        return os.path.expanduser("~/Library/Android/sdk")
    return os.path.expanduser("~/Android/Sdk")


def tool(directory, name):
    exts = (".exe", ".cmd", ".bat", "") if platform.system() == "Windows" else ("",)
    for ext in exts:
        path = os.path.join(directory, name + ext)
        if os.path.isfile(path):
            return path
    sys.exit("missing tool " + name + " in " + directory)


def main():
    sdk = sdk_root()
    ndk = os.environ.get("ANDROID_NDK_HOME") or newest(os.path.join(sdk, "ndk", "*"))
    build_tools = newest(os.path.join(sdk, "build-tools", "*"))
    android_jar = os.path.join(newest(os.path.join(sdk, "platforms", "android-*")), "android.jar")
    host = {"Windows": "windows-x86_64", "Darwin": "darwin-x86_64"}.get(platform.system(), "linux-x86_64")
    bin_dir = os.path.join(ndk, "toolchains", "llvm", "prebuilt", host, "bin")
    clang = tool(bin_dir, "aarch64-linux-android{0}-clang".format(API))

    env = dict(os.environ)
    env["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"] = clang
    env["CC_aarch64_linux_android"] = clang
    env["AR_aarch64_linux_android"] = tool(bin_dir, "llvm-ar")
    cargo = ["cargo", "build", "--release", "--target", TARGET, "-p", "compushady-android-mandelbrot"]
    if "--utils" in sys.argv:
        cargo += ["--features", "utils"]
    subprocess.check_call(cargo, cwd=ROOT, env=env)
    library = os.path.join(os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "target")), TARGET, "release", "libmandelbrot.so")

    out = os.path.join(ROOT, "target", "android-mandelbrot")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    unaligned = os.path.join(out, "unaligned.apk")
    subprocess.check_call(
        [tool(build_tools, "aapt2"), "link", "-o", unaligned, "--manifest", os.path.join(HERE, "AndroidManifest.xml"), "-I", android_jar]
    )
    with zipfile.ZipFile(unaligned, "a") as apk:
        # stored (not deflated) and page aligned below, so it can be mapped directly
        apk.write(library, "lib/arm64-v8a/libmandelbrot.so", compress_type=zipfile.ZIP_STORED)
    aligned = os.path.join(out, "aligned.apk")
    subprocess.check_call([tool(build_tools, "zipalign"), "-f", "-P", "16", "4", unaligned, aligned])
    apk = os.path.join(out, "compushady-mandelbrot.apk")
    keystore = os.path.join(os.path.expanduser("~"), ".android", "debug.keystore")
    subprocess.check_call(
        [
            tool(build_tools, "apksigner"),
            "sign",
            "--ks", keystore,
            "--ks-pass", "pass:android",
            "--ks-key-alias", "androiddebugkey",
            "--key-pass", "pass:android",
            "--out", apk,
            aligned,
        ]
    )
    print("APK:", apk)

    adb = [tool(os.path.join(sdk, "platform-tools"), "adb")]
    if os.environ.get("ANDROID_SERIAL"):
        adb += ["-s", os.environ["ANDROID_SERIAL"]]
    if "--install" in sys.argv or "--run" in sys.argv:
        subprocess.check_call(adb + ["install", "-r", apk])
    if "--run" in sys.argv:
        subprocess.check_call(adb + ["shell", "am", "start", "-n", PACKAGE + "/android.app.NativeActivity"])


if __name__ == "__main__":
    main()
