"""Packaging for the compushady Python module.

The native part is the Rust C-ABI library (crates/compushady-capi), driven through ctypes, so a
single wheel per platform (tag ``py3-none-<platform>``) works on every CPython from 3.6 on.

Environment variables:
  COMPUSHADY_NATIVE_LIB  use this prebuilt library instead of running cargo
  COMPUSHADY_DXC_DIR     directory with dxcompiler/dxil shared libraries (and licenses) to bundle
  COMPUSHADY_WHEEL_PLAT  force the wheel platform tag (scripts/release.py uses it on macOS)
  CARGO                  cargo executable (default: "cargo")
"""
import os
import platform
import re
import shutil
import subprocess

from setuptools import setup
from setuptools.dist import Distribution
from setuptools.command.build_py import build_py
from setuptools.command.install import install

try:
    from wheel.bdist_wheel import bdist_wheel
except ImportError:  # pragma: no cover
    bdist_wheel = None

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = platform.system()

if SYSTEM == "Windows":
    NATIVE = "compushady_native.dll"
    DXC_LIBS = ["dxcompiler.dll", "dxil.dll"]
elif SYSTEM == "Darwin":
    NATIVE = "libcompushady_native.dylib"
    DXC_LIBS = ["libdxcompiler.dylib", "libdxil.dylib"]
else:
    NATIVE = "libcompushady_native.so"
    DXC_LIBS = ["libdxcompiler.so", "libdxil.so"]


def version():
    with open(os.path.join(HERE, "Cargo.toml")) as f:
        cargo_version = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M).group(1)
    # Cargo "1.0.0-alpha.1" -> PEP 440 "1.0.0a1"
    return re.sub(r"-alpha\.?", "a", re.sub(r"-beta\.?", "b", re.sub(r"-rc\.?", "rc", cargo_version)))


def native_library():
    prebuilt = os.environ.get("COMPUSHADY_NATIVE_LIB")
    if prebuilt:
        return prebuilt
    cargo = os.environ.get("CARGO", "cargo")
    subprocess.check_call([cargo, "build", "--release", "-p", "compushady-capi"], cwd=HERE)
    return os.path.join(HERE, "target", "release", NATIVE)


def default_dxc_dir():
    """third_party/dxc/<host> as filled by scripts/fetch_dxc.py, if present."""
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    name = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(SYSTEM, "")
    path = os.path.join(HERE, "third_party", "dxc", "{0}-{1}".format(name, arch))
    return path if os.path.isdir(path) else None


class BuildPyWithNative(build_py):
    def run(self):
        build_py.run(self)
        lib_dir = os.path.join(self.build_lib, "compushady", "lib")
        if not os.path.isdir(lib_dir):
            os.makedirs(lib_dir)
        shutil.copy(native_library(), os.path.join(lib_dir, NATIVE))
        dxc_dir = os.environ.get("COMPUSHADY_DXC_DIR") or default_dxc_dir()
        if dxc_dir:
            for name in DXC_LIBS:
                path = os.path.join(dxc_dir, name)
                if os.path.isfile(path):
                    shutil.copy(path, os.path.join(lib_dir, name))
            # DXC is redistributed under its own licenses: ship them with it
            for name in sorted(os.listdir(dxc_dir)):
                if name.upper().startswith(("LICENSE", "LICENCE")):
                    shutil.copy(os.path.join(dxc_dir, name), os.path.join(lib_dir, "DXC-" + name))


class BinaryDistribution(Distribution):
    """The package carries native libraries: install to platlib, not purelib."""

    def has_ext_modules(self):
        return True


class InstallPlatlib(install):
    """Old distutils picks platlib only for real ext_modules, not has_ext_modules()."""

    def finalize_options(self):
        install.finalize_options(self)
        if self.distribution.has_ext_modules():
            self.install_lib = self.install_platlib


cmdclass = {"build_py": BuildPyWithNative, "install": InstallPlatlib}

if bdist_wheel is not None:

    class PlatformWheel(bdist_wheel):
        """Platform specific (native library inside) but Python version independent (ctypes)."""

        def finalize_options(self):
            bdist_wheel.finalize_options(self)
            self.root_is_pure = False

        def get_tag(self):
            _, _, plat = bdist_wheel.get_tag(self)
            if os.environ.get("COMPUSHADY_WHEEL_PLAT"):
                # e.g. macosx_11_0_universal2 for a lipo'd native library
                return "py3", "none", os.environ["COMPUSHADY_WHEEL_PLAT"]
            if plat.endswith("universal2"):
                # cargo builds for the host architecture only
                arch = "arm64" if platform.machine() == "arm64" else "x86_64"
                plat = "macosx_11_0_arm64" if arch == "arm64" else "macosx_10_12_x86_64"
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = PlatformWheel


with open(os.path.join(HERE, "README.md"), encoding="utf8") as f:
    long_description = f.read()

setup(
    name="compushady",
    version=version(),
    description="Run GPU compute shaders from Python on D3D12, Vulkan, Metal and WebGPU",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Roberto De Ioris",
    url="https://github.com/rdeioris/compushady",
    license="MIT AND MPL-2.0",
    python_requires=">=3.6",
    package_dir={"": "python"},
    packages=["compushady", "compushady.backends", "compushady.shaders"],
    # The licences of what the native library is built from beyond compushady's own (HTML pages).
    package_data={"compushady": ["LICENSES.txt"]},
    cmdclass=cmdclass,
    distclass=BinaryDistribution,
    zip_safe=False,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Rust",
        "License :: OSI Approved :: MIT License",
        "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)",
        "Topic :: Multimedia :: Graphics",
        "Topic :: Scientific/Engineering",
    ],
)
