import gc
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from compushady import HEAP_READBACK, Buffer, Compute, ShaderError
from compushady.formats import R32_UINT
from compushady.shaders import cache, hlsl, wgsl
import compushady.config
from compushady._native import Backend

compushady.config.set_debug(True)

# The cache is off in a source checkout, so the other tests always run the compilers. These
# tests turn it on, each on a directory of its own.

SHADER = """RWBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = VALUE; }
"""

INCLUDING = """#include "lib/a.hlsl"
RWBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A(); }
"""

WGSL = """@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(1) fn main() { output[0] = 7u; }
"""

# What a child process does: compile SHADER with VALUE=n for each argument, print the stats.
CHILD = """import sys
from compushady.shaders import cache, hlsl
import compushady
source = sys.stdin.read()
for value in sys.argv[1:]:
    blob = hlsl.compile(source, defines={"VALUE": value})
    print("blob", value, bytes(blob).hex())
stats = cache.stats()
print("stats", cache.get_dir(), stats.hits, stats.misses, stats.entries)
"""


def lib(value):
    return {"lib/a.hlsl": '#include "b.hlsl"\nuint A() { return B() + 1; }\n', "lib/b.hlsl": "uint B() {{ return {0}; }}\n".format(value)}


def child(values, **variables):
    env = dict((k, v) for k, v in os.environ.items() if not k.startswith("COMPUSHADY_CACHE"))
    env.update(variables)
    return subprocess.Popen([sys.executable, "-c", CHILD] + [str(v) for v in values], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def finish(process):
    out, err = process.communicate(SHADER.encode())
    if process.returncode != 0:
        raise AssertionError(err.decode())
    lines = out.decode().splitlines()
    blobs = dict((line.split()[1], line.split()[2]) for line in lines if line.startswith("blob "))
    directory, hits, misses, entries = [line for line in lines if line.startswith("stats ")][0].split(" ", 1)[1].rsplit(" ", 3)
    return blobs, directory, int(hits), int(misses), int(entries)


class ShaderCacheTests(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="compushady-cache-test-")
        cache.set_dir(self.dir)
        cache.set_max_size(256 << 20)

    def tearDown(self):
        cache.set_enabled(False)
        shutil.rmtree(self.dir, ignore_errors=True)

    def counted(self, call):
        """``(result, hits, misses)`` of ``call()``."""
        before = cache.stats()
        result = call()
        after = cache.stats()
        return result, after.hits - before.hits, after.misses - before.misses

    def entries(self):
        folder = os.path.join(self.dir, "shaders")
        return sorted(os.path.join(folder, name) for name in os.listdir(folder) if name.endswith(".bin"))

    def compile(self, value=7, **options):
        return self.counted(lambda: hlsl.compile(SHADER, defines={"VALUE": value}, **options))

    def test_off_in_a_source_checkout(self):
        # Unless COMPUSHADY_CACHE is set, as the other test files run.
        blobs, directory, hits, misses, entries = finish(child([1, 1]))
        self.assertEqual((directory, hits, misses, entries), ("None", 0, 0, 0))

    def test_hit_and_miss(self):
        self.assertEqual(os.path.normcase(cache.get_dir()), os.path.normcase(self.dir))
        first, hits, misses = self.compile()
        self.assertEqual(hits, 0)
        self.assertGreaterEqual(misses, 1)
        stats = cache.stats()
        self.assertEqual(stats.entries, len(self.entries()))
        self.assertEqual(stats.bytes, sum(os.path.getsize(e) for e in self.entries()))
        self.assertGreater(stats.bytes, len(first))
        second, hits, misses = self.compile()
        self.assertEqual((hits, misses), (1, 0))
        self.assertEqual(bytes(first), bytes(second))
        self.assertEqual((second.entry_point, second.binary_type), (first.entry_point, first.binary_type))
        # A shader that does not compile is not stored, and fails again.
        for _ in range(2):
            with self.assertRaises(ShaderError):
                hlsl.compile("void main() { missing = 1; }")
        self.assertEqual(cache.stats().entries, stats.entries)

    def test_cached_shader_runs(self):
        for expected_hits in (0, 1):
            shader, hits, _ = self.compile(42)
            self.assertEqual(hits, expected_hits)
            output = Buffer(4, format=R32_UINT)
            readback = Buffer(4, HEAP_READBACK)
            Compute(shader, uav=[output]).dispatch(1, 1, 1)
            output.copy_to(readback)
            self.assertEqual(struct.unpack("I", readback.readback()), (42,))
            self.assertEqual(shader.reflection, {"output": ("uav", 0)})

    def test_key(self):
        variants = [
            dict(),
            dict(value=8),
            dict(name="shader.hlsl"),
            dict(hlsl_version=2018),
            dict(optimization=0),
            dict(optimization=1),
            dict(debug_info=True),
            dict(warnings_as_errors=True),
            dict(row_major=True),
            dict(spirv_env="vulkan1.2"),
            dict(target="cs_6_2"),
            dict(target="cs_6_2", enable_16bit_types=True),
        ]
        blobs = []
        for variant in variants:
            blob, hits, misses = self.compile(**variant)
            self.assertEqual((hits, misses), (0, 1), variant)
            blobs.append(bytes(blob))
        for variant, expected in zip(variants, blobs):
            blob, hits, misses = self.compile(**variant)
            self.assertEqual((hits, misses), (1, 0), variant)
            self.assertEqual(bytes(blob), expected, variant)
        other = SHADER.replace("void main()", "void other()")
        self.assertEqual(self.counted(lambda: hlsl.compile(other, "other", defines={"VALUE": 7}))[1:], (0, 1))

    def test_edited_include(self):
        compile = lambda includes: self.counted(lambda: hlsl.compile(INCLUDING, includes=includes))
        three, hits, misses = compile(lib(3))
        self.assertEqual((hits, misses), (0, 1))
        self.assertEqual(compile(lib(3))[1:], (1, 0))
        four, hits, misses = compile(lib(4))
        self.assertEqual((hits, misses), (0, 1))
        self.assertNotEqual(bytes(three), bytes(four))
        self.assertEqual(compile(lib(4))[1:], (1, 0))
        # A callable is asked for the files again, and a different answer is a miss.
        asked = []
        files = lib(4)

        def resolve(path):
            asked.append(path)
            return files.get(path)

        again, hits, misses = compile(resolve)
        self.assertEqual((hits, misses), (1, 0))
        self.assertEqual(bytes(again), bytes(four))
        self.assertEqual(sorted(asked), ["lib/a.hlsl", "lib/b.hlsl"])
        files.update(lib(5))
        self.assertEqual(compile(resolve)[1:], (0, 1))
        # Files on disk, edited in place.
        root = os.path.join(self.dir, "include-root")
        os.makedirs(os.path.join(root, "lib"))

        def write(value):
            for path, text in lib(value).items():
                with open(os.path.join(root, path), "w") as f:
                    f.write(text)

        on_disk = lambda: self.counted(lambda: hlsl.compile(INCLUDING, include_dirs=[root], defines={"ON_DISK": 1}))
        write(6)
        six, hits, misses = on_disk()
        self.assertEqual((hits, misses), (0, 1))
        self.assertEqual(on_disk()[1:], (1, 0))
        write(7)
        seven, hits, misses = on_disk()
        self.assertEqual((hits, misses), (0, 1))
        self.assertNotEqual(bytes(six), bytes(seven))
        self.assertEqual(on_disk()[1:], (1, 0))

    def test_damaged_entries(self):
        good, _, _ = self.compile()
        (entry,) = self.entries()
        with open(entry, "rb") as f:
            whole = f.read()
        flipped = bytearray(whole)
        flipped[len(whole) // 2] ^= 0x40
        for damaged in (whole[:len(whole) // 2], whole[:-1], b"", bytes(flipped), whole + b"\0", b"not a cache entry"):
            with open(entry, "wb") as f:
                f.write(damaged)
            blob, hits, misses = self.compile()
            self.assertEqual((hits, misses), (0, 1))
            self.assertEqual(bytes(blob), bytes(good))
            with open(entry, "rb") as f:
                self.assertEqual(f.read(), whole)
            self.assertEqual(self.compile()[1:], (1, 0))

    def test_eviction(self):
        def compile(value):
            time.sleep(0.03)  # the file times order the entries
            return self.compile(100000 + value)[1:]

        for value in range(4):
            self.assertEqual(compile(value), (0, 1))
        size = cache.stats().bytes // 4
        cap = size * 4 + size // 2
        cache.set_max_size(cap)
        self.assertEqual(cache.get_max_size(), cap)
        self.assertEqual(compile(0), (1, 0))
        self.assertEqual(compile(4), (0, 1))
        stats = cache.stats()
        self.assertEqual(stats.entries, 3)
        self.assertLessEqual(stats.bytes, cap)
        for value in (0, 3, 4):
            self.assertEqual(compile(value), (1, 0), value)
        for value in (1, 2):
            self.assertEqual(compile(value), (0, 1), value)

    def test_disable_and_clear(self):
        self.compile(1)
        self.compile(2)
        self.assertEqual(cache.stats().entries, 2)
        cache.clear()
        self.assertEqual(cache.stats()[2:], (0, 0))
        self.assertEqual(self.compile(1)[1:], (0, 1))
        cache.set_enabled(False)
        self.assertIsNone(cache.get_dir())
        before = cache.stats()
        self.assertEqual(self.compile(1)[1:], (0, 0))
        self.assertEqual(self.compile(3)[1:], (0, 0))
        self.assertEqual(cache.stats(), before._replace(entries=0, bytes=0))
        cache.set_enabled(True)
        self.assertEqual(cache.stats().entries, 1)
        self.assertEqual(self.compile(1)[1:], (1, 0))

    def test_pipeline_cache(self):
        name = compushady.config.wanted_backend
        if name not in ("d3d12", "vulkan"):
            self.skipTest("no driver pipeline cache on " + name)
        folder = os.path.join(self.dir, "pipelines")

        def run(enable):
            backend = Backend(name)
            if enable:
                backend.enable_pipeline_cache()
            with mock.patch.dict(os.environ):
                os.environ.pop("COMPUSHADY_PIPELINE_CACHE", None)
                device = compushady._best_of(backend.get_discovered_devices())
            output = Buffer(4, format=R32_UINT, device=device)
            readback = Buffer(4, HEAP_READBACK, device=device)
            Compute(hlsl.compile(SHADER, defines={"VALUE": 3}), uav=[output], device=device).dispatch(1, 1, 1)
            output.copy_to(readback)
            self.assertEqual(struct.unpack("I", readback.readback()), (3,))
            # The file is written when the device goes.
            del output, readback, device, backend
            gc.collect()
            if not os.path.isdir(folder):
                return []
            return [(f, os.path.getsize(os.path.join(folder, f))) for f in sorted(os.listdir(folder))]

        self.assertEqual(run(False), [])
        files = run(True)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0][0].startswith(name + "-"), files)
        self.assertGreater(files[0][1], 64)
        # The next device finds its pipeline there, and adds nothing.
        self.assertEqual(run(True), files)
        cache.clear()
        self.assertEqual(os.listdir(folder), [])

    def test_wgsl(self):
        first, hits, misses = self.counted(lambda: wgsl.compile(WGSL))
        self.assertEqual(hits, 0)
        self.assertGreaterEqual(misses, 1)
        second, hits, misses = self.counted(lambda: wgsl.compile(WGSL))
        self.assertEqual((hits, misses), (1, 0))
        self.assertEqual(bytes(first), bytes(second))
        self.assertEqual((second.entry_point, second.workgroup_size), (first.entry_point, first.workgroup_size))

    def test_environment(self):
        # COMPUSHADY_CACHE=0 wins over a directory; COMPUSHADY_CACHE=1 turns the cache on in a
        # source checkout, and a second process hits what the first one stored.
        off = finish(child([1, 1], COMPUSHADY_CACHE="0", COMPUSHADY_CACHE_DIR=self.dir))
        self.assertEqual(off[1:], ("None", 0, 0, 0))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "shaders")))
        blobs, directory, hits, misses, entries = finish(child([1, 1], COMPUSHADY_CACHE="1", COMPUSHADY_CACHE_DIR=self.dir))
        self.assertEqual(os.path.normcase(directory), os.path.normcase(self.dir))
        self.assertEqual((hits, misses, entries), (1, 1, 1))
        again = finish(child([1], COMPUSHADY_CACHE="1", COMPUSHADY_CACHE_DIR=self.dir))
        self.assertEqual((again[0], again[2:]), (blobs, (1, 0, 1)))
        self.assertEqual(blobs, off[0])

    def test_processes_writing_the_same_entries(self):
        values = list(range(200, 210))
        processes = [child(values + values, COMPUSHADY_CACHE="1", COMPUSHADY_CACHE_DIR=self.dir) for _ in range(6)]
        results = [finish(process) for process in processes]
        cache.set_enabled(False)
        expected = dict((str(value), bytes(hlsl.compile(SHADER, defines={"VALUE": value})).hex()) for value in values)
        cache.set_enabled(True)
        for blobs, _, hits, misses, _ in results:
            self.assertEqual(blobs, expected)
            self.assertEqual(hits + misses, 2 * len(values))
        self.assertEqual(len(self.entries()), len(values))
        self.assertEqual([name for name in os.listdir(os.path.join(self.dir, "shaders")) if name.endswith(".tmp")], [])
        for value in values:
            blob, hits, misses = self.compile(value)
            self.assertEqual((hits, misses), (1, 0))
            self.assertEqual(bytes(blob).hex(), expected[str(value)])


if __name__ == "__main__":
    unittest.main()
