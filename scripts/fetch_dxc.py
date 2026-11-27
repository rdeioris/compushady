"""Download the pinned DirectXShaderCompiler release into third_party/dxc/<platform>/.

Only dxcompiler, dxil and the license files are extracted. Archives are verified against pinned SHA-256 digests.
macOS and Android have no official binaries: build them from source (see Build.md).

    python scripts/fetch_dxc.py [windows-x64|windows-arm64|linux-x64 ...]
"""
import hashlib
import io
import os
import platform
import sys
import tarfile
import urllib.request
import zipfile

VERSION = "v1.9.2609"
BASE = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/" + VERSION + "/"
ARCHIVES = {
    "windows": ("dxc_2026_09_29.zip", "ad31b1fc8443175d204f77a611fdb3ef2ec42759bdc2f1167368de24a4a7e7f1"),
    "linux": ("linux_dxc_2026_09_28.x86_x64.tar.gz", "96faadc7f5c282d2ffda49804beb4c3ee38127bc252b723234e3c5cdf7aa39a1"),
}
# The licenses ship next to the libraries (and inside the wheels that bundle them).
WINDOWS_LICENSES = {"LICENCE-MIT.txt": "LICENSE-MIT.txt", "LICENSE-LLVM.txt": "LICENSE-LLVM.txt", "LICENSE-MS.txt": "LICENSE-MS.txt"}
LINUX_LICENSES = {"./LICENSE-LLVM.txt": "LICENSE-LLVM.txt", "./LICENSE-MS.txt": "LICENSE-MS.txt"}
# platform -> (archive, {member path: output name})
TARGETS = {
    "windows-x64": ("windows", {"bin/x64/dxcompiler.dll": "dxcompiler.dll", "bin/x64/dxil.dll": "dxil.dll", **WINDOWS_LICENSES}),
    "windows-arm64": ("windows", {"bin/arm64/dxcompiler.dll": "dxcompiler.dll", "bin/arm64/dxil.dll": "dxil.dll", **WINDOWS_LICENSES}),
    "linux-x64": ("linux", {"./lib/libdxcompiler.so": "libdxcompiler.so", "./lib/libdxil.so": "libdxil.so", **LINUX_LICENSES}),
}
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "dxc")


def host_target():
    machine = platform.machine().lower()
    if platform.system() == "Windows":
        return "windows-arm64" if machine in ("arm64", "aarch64") else "windows-x64"
    if platform.system() == "Linux" and machine in ("x86_64", "amd64"):
        return "linux-x64"
    sys.exit("no prebuilt DXC for this platform; build it from source (see Build.md)")


def download(kind):
    name, digest = ARCHIVES[kind]
    cache = os.path.join(ROOT, "downloads", name)
    if not os.path.isfile(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        print("downloading", BASE + name)
        data = urllib.request.urlopen(BASE + name).read()
        with open(cache, "wb") as f:
            f.write(data)
    with open(cache, "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != digest:
        os.remove(cache)
        sys.exit("checksum mismatch for " + name)
    return data


def write(path, data):
    """Skip files already up to date (a loaded DLL can't be overwritten on Windows)."""
    if os.path.isfile(path):
        with open(path, "rb") as f:
            if f.read() == data:
                return
    with open(path, "wb") as f:
        f.write(data)


def extract(target):
    kind, members = TARGETS[target]
    data = download(kind)
    out = os.path.join(ROOT, target)
    os.makedirs(out, exist_ok=True)
    if kind == "windows":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member, name in members.items():
                write(os.path.join(out, name), archive.read(member))
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            for member, name in members.items():
                entry = archive.getmember(member)
                while entry.issym():  # versioned .so symlinks
                    entry = archive.getmember(os.path.normpath(os.path.join(os.path.dirname(entry.name), entry.linkname)).replace("\\", "/"))
                write(os.path.join(out, name), archive.extractfile(entry).read())
    with open(os.path.join(out, "VERSION"), "w") as f:
        f.write(VERSION + "\n")
    print(target, "->", out)


if __name__ == "__main__":
    for t in sys.argv[1:] or [host_target()]:
        extract(t)
