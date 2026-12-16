"""How much of each Python call is the binding: ctypes and the compushady Python layers.

Every case is timed at up to four levels:

  public   the compushady API (compushady.CommandList.dispatch, Buffer.upload...)
  _native  the ctypes wrapper objects in compushady._native
  ctypes   the bare ctypes function, arguments already unwrapped
  C        the same C API call in a C loop (scripts/bench_binding_loop.c): no Python at all

C is what a native extension could at best approach (a PyO3 call adds roughly 50-150 ns);
"ctypes - C" is what ctypes costs, "public - ctypes" what the Python layers above it cost.

    python scripts/bench_binding.py [--quick] [--json out.json]

The C loop is built with $CC (default cc) into a temporary folder; without a compiler that
column is left out.
"""
import argparse
import ctypes
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import compushady
from compushady import _native
from compushady.shaders import hlsl

try:
    import numpy
except ImportError:
    numpy = None

_lib = _native._lib
_clock = time.perf_counter_ns
HERE = os.path.dirname(os.path.abspath(__file__))


def build_loop():
    """The C loops as a ctypes library, or None."""
    if platform.system() == "Windows":
        return None  # MSVC needs a developer prompt; the Linux and macOS boxes have cc
    cc = os.environ.get("CC", "cc")
    if not shutil.which(cc):
        return None
    out = os.path.join(tempfile.mkdtemp(prefix="cs-bench-"), "bench_binding_loop.so")
    subprocess.check_call([cc, "-O2", "-shared", "-fPIC", "-o", out, os.path.join(HERE, "bench_binding_loop.c")])
    lib = ctypes.CDLL(out)
    vp, u32, sz, u64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_uint64
    lib.loop_dispatch.argtypes = [vp, vp, vp, vp, sz, u32]
    lib.loop_cap.argtypes = [vp, vp, u32]
    lib.loop_upload.argtypes = [vp, vp, vp, sz, u32]
    for f in (lib.loop_dispatch, lib.loop_cap, lib.loop_upload):
        f.restype = u64
    return lib


def fn_address(name):
    return ctypes.cast(getattr(_lib, name), ctypes.c_void_p).value


def best(run, n, repeat):
    """Nanoseconds per operation: the best of ``repeat`` runs of ``run(n)`` (which returns the
    nanoseconds its timed part took)."""
    results = []
    for _ in range(repeat):
        elapsed = run(n)
        if elapsed is None or elapsed >= 2**63:
            return None
        results.append(elapsed / n)
    return min(results)


def fmt(ns):
    if ns is None:
        return "-"
    if ns >= 1e6:
        return "{0:.2f} ms".format(ns / 1e6)
    if ns >= 1e3:
        return "{0:.2f} us".format(ns / 1e3)
    return "{0:.0f} ns".format(ns)


class Bench:
    def __init__(self, quick):
        self.scale = 0.1 if quick else 1.0
        self.repeat = 3 if quick else 7
        self.loop = build_loop()
        self.device = compushady.get_current_device()
        self.rows = []

        self.buffer = compushady.Buffer(64, format=compushady.formats.R32G32B32A32_UINT)
        self.compute = compushady.Compute(
            hlsl.compile(
                """
            RWBuffer<uint4> buffer : register(u0);
            [numthreads(1, 1, 1)]
            void main() { buffer[0] += uint4(1, 1, 1, 1); }
            """
            ),
            uav=[self.buffer],
        )
        self.compute_push = compushady.Compute(
            hlsl.compile(
                """
            struct Push { uint4 value; };
            [[vk::push_constant]] ConstantBuffer<Push> push;
            RWBuffer<uint4> buffer : register(u0);
            [numthreads(1, 1, 1)]
            void main() { buffer[0] += push.value; }
            """
            ),
            uav=[self.buffer],
            push_size=16,
        )
        self.push = struct.pack("<4I", 1, 2, 3, 4)

    def n(self, count):
        return max(int(count * self.scale), 1)

    def row(self, name, **levels):
        self.rows.append((name, levels))
        public, native, raw, c = (levels.get(k) for k in ("public", "_native", "ctypes", "C"))
        print(
            "{0:<38} {1:>10} {2:>10} {3:>10} {4:>10}".format(name, fmt(public), fmt(native), fmt(raw), fmt(c)),
            flush=True,
        )

    # -- floors ---------------------------------------------------------------------------

    def python_floor(self):
        def empty(n):
            start = _clock()
            for _ in range(n):
                pass
            return _clock() - start

        def call(n):
            f = lambda: None
            start = _clock()
            for _ in range(n):
                f()
            return _clock() - start

        n = self.n(1000000)
        self.row("empty Python loop iteration", public=best(empty, n, self.repeat))
        self.row("Python call of an empty lambda", public=best(call, n, self.repeat))

    def getter(self):
        device = self.device
        handle = device._as_parameter_
        f = _lib.compushady_device_has_async_compute

        def public(n):
            start = _clock()
            for _ in range(n):
                device.has_async_compute
            return _clock() - start

        def raw(n):
            start = _clock()
            for _ in range(n):
                f(handle)
            return _clock() - start

        levels = {}
        n = self.n(500000)
        levels["_native"] = best(public, n, self.repeat)
        levels["ctypes"] = best(raw, n, self.repeat)
        if self.loop:
            address = fn_address("compushady_device_has_async_compute")
            levels["C"] = best(lambda n: self.loop.loop_cap(address, handle, n), n, self.repeat)
        self.row("device.has_async_compute (1 arg)", **levels)

        # What _keeps_device (the wrapper around every _Handle method) adds to a call.
        class Plain(object):
            def method(self, x):
                return x

        class Wrapped(Plain):
            method = _native._keeps_device(Plain.method)

        def calls(obj):
            def run(n):
                m = obj.method
                start = _clock()
                for _ in range(n):
                    m(1)
                return _clock() - start

            return run

        plain = best(calls(Plain()), n, self.repeat)
        wrapped = best(calls(Wrapped()), n, self.repeat)
        self.row("  _keeps_device wrapper overhead", _native=wrapped - plain)

    # -- recording ------------------------------------------------------------------------

    def record(self, label, compute, push):
        f = _lib.compushady_command_list_dispatch
        address = fn_address("compushady_command_list_dispatch")
        push_len = len(push) if push else 0

        def timed(record):
            def run(n):
                cl = compushady.CommandList()
                elapsed = record(cl, n)
                cl.submit().wait()
                return elapsed

            return run

        def public(cl, n):
            start = _clock()
            for _ in range(n):
                cl.dispatch(compute, 1, 1, 1, push)
            return _clock() - start

        def native(cl, n):
            h, c = cl.handle, compute.handle
            start = _clock()
            for _ in range(n):
                h.dispatch(c, 1, 1, 1, push)
            return _clock() - start

        def raw(cl, n):
            h, c = cl.handle._as_parameter_, compute.handle._as_parameter_
            start = _clock()
            for _ in range(n):
                f(h, c, 1, 1, 1, push, push_len)
            return _clock() - start

        def c_loop(cl, n):
            return self.loop.loop_dispatch(address, cl.handle._as_parameter_, compute.handle._as_parameter_, push, push_len, n)

        n = self.n(20000)
        levels = {
            "public": best(timed(public), n, self.repeat),
            "_native": best(timed(native), n, self.repeat),
            "ctypes": best(timed(raw), n, self.repeat),
        }
        if self.loop:
            levels["C"] = best(timed(c_loop), n, self.repeat)
        self.row(label, **levels)

    # -- round trips ----------------------------------------------------------------------

    def immediate_dispatch(self):
        compute = self.compute
        f = _lib.compushady_compute_dispatch
        handle = compute.handle._as_parameter_

        def public(n):
            start = _clock()
            for _ in range(n):
                compute.dispatch(1, 1, 1)
            return _clock() - start

        def raw(n):
            start = _clock()
            for _ in range(n):
                f(handle, 1, 1, 1, None, 0)
            return _clock() - start

        n = self.n(2000)
        self.row(
            "Compute.dispatch (submit + wait)",
            public=best(public, n, self.repeat),
            ctypes=best(raw, n, self.repeat),
        )

    def resubmit(self):
        if not self.device.has_reusable_lists:
            return
        cl = compushady.CommandList(reusable=True)
        cl.dispatch(self.compute, 1, 1, 1)
        recorded = cl.finish()

        def public(n):
            start = _clock()
            for _ in range(n):
                recorded.submit().wait()
            return _clock() - start

        self.row("RecordedList.submit().wait()", public=best(public, self.n(2000), self.repeat))

    # -- transfers ------------------------------------------------------------------------

    def upload(self, heap, heap_name, size, kind):
        buffer = compushady.Buffer(size, heap)
        if kind == "bytes":
            data = os.urandom(size)
        elif kind == "bytearray":
            data = bytearray(os.urandom(size))
        else:
            data = numpy.frombuffer(os.urandom(size), dtype=numpy.uint8).copy()
        f = _lib.compushady_resource_upload
        address = fn_address("compushady_resource_upload")
        handle = buffer.handle._as_parameter_
        pointer, length, keep = _native._readable(data)

        def public(n):
            start = _clock()
            for _ in range(n):
                buffer.upload(data)
            return _clock() - start

        def raw(n):
            start = _clock()
            for _ in range(n):
                f(handle, pointer, length, 0)
            return _clock() - start

        n = self.n(max(min(200000000 // max(size, 1), 20000), 5))
        levels = {"public": best(public, n, self.repeat), "ctypes": best(raw, n, self.repeat)}
        if self.loop:
            levels["C"] = best(lambda n: self.loop.loop_upload(address, handle, pointer, length, n), n, self.repeat)
        self.row("upload {0} {1} ({2})".format(heap_name, size_name(size), kind), **levels)

    def readback(self, size):
        buffer = compushady.Buffer(size, compushady.HEAP_READBACK)
        into = bytearray(size)
        n = self.n(max(min(200000000 // size, 20000), 5))

        def loop(body):
            def run(n):
                start = _clock()
                for _ in range(n):
                    body()
                return _clock() - start

            return run

        view = buffer.map()
        source = (ctypes.c_char * size).from_buffer_copy(os.urandom(size))
        target = (ctypes.c_char * size)()
        name = size_name(size)
        self.row("readback {0} -> bytes".format(name), public=best(loop(lambda: buffer.readback(size)), n, self.repeat))
        self.row("readback {0} -> bytearray".format(name), public=best(loop(lambda: buffer.readback(into)), n, self.repeat))
        self.row("map() {0} -> bytes(view)".format(name), public=best(loop(lambda: bytes(view)), n, self.repeat))
        self.row(
            "  one memmove of {0} (reference)".format(name),
            ctypes=best(loop(lambda: ctypes.memmove(target, source, size)), n, self.repeat),
        )

    def run(self):
        device = self.device
        print("compushady {0}, backend {1}, device {2}".format(compushady.__version__ if hasattr(compushady, "__version__") else "?", compushady.get_backend().name, device.name))
        print("Python {0} ({1}), {2}".format(platform.python_version(), platform.python_implementation(), platform.platform()))
        print("C loop: {0}".format("built" if self.loop else "not available"))
        print()
        print("{0:<38} {1:>10} {2:>10} {3:>10} {4:>10}".format("per call", "public", "_native", "ctypes", "C"))
        print("-" * 82)
        self.python_floor()
        self.getter()
        self.record("CommandList.dispatch (record)", self.compute, None)
        self.record("CommandList.dispatch + 16 B push", self.compute_push, self.push)
        self.immediate_dispatch()
        self.resubmit()
        for size in (64, 64 * 1024, 16 * 1024 * 1024):
            for kind in ("bytes", "bytearray", "numpy"):
                if kind == "numpy" and numpy is None:
                    continue
                self.upload(compushady.HEAP_UPLOAD, "UPLOAD", size, kind)
        for size in (64, 64 * 1024, 16 * 1024 * 1024):
            self.readback(size)


def size_name(size):
    if size >= 1024 * 1024:
        return "{0} MiB".format(size // (1024 * 1024))
    if size >= 1024:
        return "{0} KiB".format(size // 1024)
    return "{0} B".format(size)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a tenth of the iterations, 3 repeats")
    parser.add_argument("--json", help="also write the results here")
    args = parser.parse_args()
    bench = Bench(args.quick)
    bench.run()
    if args.json:
        with open(args.json, "w") as f:
            json.dump([{"case": name, "ns": levels} for name, levels in bench.rows], f, indent=1)


if __name__ == "__main__":
    main()
