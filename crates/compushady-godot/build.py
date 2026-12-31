#!/usr/bin/env python3
"""Builds the extension for this computer and puts it into project/addons/compushady.

    python build.py                       build
    python build.py --test GODOT          build, then run the tests with this Godot, headless
    python build.py --test GODOT --gpu    the same in a window, on the GPU too
"""
import argparse
import os
import pathlib
import platform
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE / "project"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--test", metavar="GODOT", help="the Godot program")
parser.add_argument("--gpu", action="store_true", help="test in a window")
parser.add_argument("--jobs", type=int, help="for cargo")
args = parser.parse_args()

arm = platform.machine().lower() in ("arm64", "aarch64")
folder, name = {
    "win32": ("windows-x64", "compushady_godot.dll"),
    "darwin": ("macos", "libcompushady_godot.dylib"),
}.get(sys.platform, ("linux-arm64" if arm else "linux-x64", "libcompushady_godot.so"))

subprocess.run(["cargo", "build", "--release"] + (["-j", str(args.jobs)] if args.jobs else []), cwd=HERE, check=True)
target = HERE / os.environ.get("CARGO_TARGET_DIR", "target")
to = PROJECT / "addons" / "compushady" / "bin" / folder
to.mkdir(parents=True, exist_ok=True)
shutil.copy2(target / "release" / name, to / name)
print(to / name)

if args.test:
    godot = [args.test, "--path", str(PROJECT)]
    # Makes Godot know the extension. Godot 4.7 may crash at the end of the first time, after it
    # did: with any extension of godot-rust, also an empty class.
    subprocess.run(godot + ["--headless", "--import"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mode = [] if args.gpu else ["--headless"]
    sys.exit(subprocess.run(godot + mode + ["-s", "test/run.gd"]).returncode)
