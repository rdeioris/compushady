"""Write the licence texts of the Rust crates in the wheels' native library into
python/compushady/LICENSES.txt, and of those in the npm package's WebAssembly module into
js/LICENSES.txt, and of those in the Godot extension into its addon, after the part written by hand.

    python scripts/licenses.py            (after every change of Cargo.lock)
    python scripts/licenses.py --check    (fails when a file is not what it would write)

The crates are those compushady-capi links on the platforms wheels are built for, and those
compushady-wasm links. Of several
licences to choose from, MIT is taken where it is one. Equal texts are written once.
"""
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = "=" * 80 + "\nLicence texts of the Rust crates in the {0} (scripts/licenses.py)\n" + "=" * 80 + "\n"
WHEEL_TARGETS = ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-apple-darwin")
GODOT_TARGETS = WHEEL_TARGETS + ("aarch64-pc-windows-msvc", "aarch64-linux-android", "x86_64-linux-android", "aarch64-apple-ios")
# File, crate, targets, what the crates are in, and the folder of the crate's workspace.
FILES = (
    ("python/compushady/LICENSES.txt", "compushady-capi", WHEEL_TARGETS, "native library", "."),
    ("js/LICENSES.txt", "compushady-wasm", ("wasm32-unknown-unknown",), "WebAssembly module", "."),
    ("crates/compushady-godot/project/addons/compushady/LICENSES.txt", "compushady-godot", GODOT_TARGETS, "Godot extension", "crates/compushady-godot"),
)
LICENCE_FILE = re.compile(r"(licen[cs]e|copying|notice|copyright|unlicense)", re.I)
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""
# Crates that ship no text of a licence that is always the same: another crate's copy of it.
SAME_EVERYWHERE = {"MPL-2.0": "Mozilla Public License", "BSL-1.0": "Boost Software License", "Apache-2.0": "Apache License"}


def output(workspace, *cmd):
    return subprocess.run(cmd, cwd=os.path.join(ROOT, workspace), stdout=subprocess.PIPE, check=True).stdout.decode("utf8")


def linked_crates(package, targets, workspace):
    crates = set()
    for target in targets:
        tree = output(workspace, "cargo", "tree", "--locked", "-p", package, "--target", target, "-e", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}")
        crates.update(tuple(line.split(" ")[:2]) for line in tree.splitlines() if line)
    return sorted((name, version[1:]) for name, version in crates if not name.startswith("compushady"))


def read(path):
    with open(path, encoding="utf8", errors="replace") as f:
        lines = [line.rstrip() for line in f.read().replace("\f", "\n").splitlines()]
    return "\n".join(lines).strip("\n")


def texts(directory, licence):
    """The licence files to show of a crate."""
    names = sorted(n for n in os.listdir(directory) if LICENCE_FILE.match(n) and os.path.isfile(os.path.join(directory, n)))
    if re.search(r"\bMIT\b", licence) and " AND " not in licence:
        mit = [n for n in names if "MIT" in n.upper()]
        names = mit or names
    return [read(os.path.join(directory, n)) for n in names]


def shown(path, title):
    """The text of a licence in another of the files."""
    with open(os.path.join(ROOT, *path.split("/")), encoding="utf8") as f:
        parts = f.read().split("\n" + "-" * 80 + "\n")
    found = ["\n".join(line[4:] for line in part.splitlines() if line.startswith("    ") or not line) for part in parts]
    return [text.strip("\n") for text in found if title in text[:200] and len(text) > 1000]


def generate(path, package, targets, workspace):
    metadata = json.loads(output(workspace, "cargo", "metadata", "--locked", "--format-version", "1", "--all-features"))
    packages = {(p["name"], p["version"]): p for p in metadata["packages"]}
    crates = [packages[c] for c in linked_crates(package, targets, workspace)]
    # Text -> the crates under it. The key ignores line breaks.
    groups, without = {}, []
    for p in crates:
        directory = os.path.dirname(p["manifest_path"])
        found = texts(directory, p["license"] or "")
        # The C++ a -sys crate compiles in.
        for path, _, files in os.walk(os.path.join(directory, "native")):
            found += [read(os.path.join(path, f)) for f in sorted(files) if f == "LICENSE"]
        for text in found:
            groups.setdefault(" ".join(text.split()), (text, []))[1].append(p)
        if not texts(directory, p["license"] or ""):
            without.append(p)
    for p in without:
        licence = p["license"]
        if re.search(r"\bMIT\b", licence):
            holder = ", ".join(re.sub(r"\s*<.*?>", "", a) for a in p["authors"]) or "the authors of {0} ({1})".format(p["name"], p["repository"])
            text = "MIT License\n\nCopyright (c) {0}\n\n{1}".format(holder, MIT)
        else:
            title = SAME_EVERYWHERE[licence]
            whole = [t for t, _ in groups.values() if title in t[:200] and len(t) > 1000]
            if not whole and path != FILES[0][0]:
                whole = shown(FILES[0][0], title)
            if not whole:
                sys.exit("{0} {1}: no text of {2} in any crate".format(p["name"], p["version"], licence))
            text = max(whole, key=len) if licence == "Apache-2.0" else min(whole, key=len)
        groups.setdefault(" ".join(text.split()), (text, []))[1].append(p)
    parts = []
    if any("IJG" in p["license"] for p in crates):
        parts.append("This software is based in part on the work of the Independent JPEG Group.\n")
    for text, users in sorted(groups.values(), key=lambda g: (g[1][0]["name"], g[1][0]["version"])):
        names = sorted({"{0} {1} ({2})".format(p["name"], p["version"], p["license"]) for p in users})
        parts.append("\n".join(names) + "\n\n" + "\n".join(("    " + line).rstrip() for line in text.splitlines()) + "\n")
    return ("\n" + "-" * 80 + "\n").join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for name, package, targets, where, workspace in FILES:
        path = os.path.join(ROOT, *name.split("/"))
        mark = MARK.format(where)
        with open(path, encoding="utf8") as f:
            now = f.read()
        new = now.split(mark)[0].rstrip("\n") + "\n\n" + mark + "\n" + generate(name, package, targets, workspace)
        if new != now:
            stale.append(name)
        if not args.check:
            with open(path, "w", encoding="utf8", newline="\n") as f:
                f.write(new)
            print("{0}: {1} KB".format(name, len(new) // 1024))
    if args.check and stale:
        sys.exit("{0} out of date: run scripts/licenses.py".format(", ".join(stale)))


if __name__ == "__main__":
    main()
