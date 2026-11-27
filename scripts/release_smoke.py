"""Smoke test for an installed compushady wheel (used by scripts/release.py).

Runs outside the source tree, against whatever `import compushady` finds. Checks that the
native library and the bundled DXC load, then runs a compute dispatch on every backend given
on the command line (default: the platform default). Python 3.6 compatible, no numpy.

    python release_smoke.py [backend ...]
"""
import os
import struct
import subprocess
import sys

SHADER = """
RWStructuredBuffer<uint> output : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    output[tid.x] = tid.x * 3 + 1;
}
"""


def run_backend():
    """Child process: one backend per process (backends are chosen at import)."""
    import compushady
    from compushady import Buffer, Compute, HEAP_READBACK
    from compushady.shaders import hlsl

    device = compushady.get_current_device()
    shader = hlsl.compile(SHADER)
    output = Buffer(64, stride=4)
    readback = Buffer(64, HEAP_READBACK)
    Compute(shader, uav=[output]).dispatch(2, 1, 1)
    output.copy_to(readback)
    values = struct.unpack("16I", readback.readback())
    expected = tuple(i * 3 + 1 for i in range(16))
    if values != expected:
        sys.exit("wrong results: {0}".format(values))
    print("  {0}: {1} OK".format(compushady.get_backend().name, device.name))


def installed_version():
    try:
        from importlib.metadata import version  # 3.8+
    except ImportError:
        from pkg_resources import get_distribution

        return get_distribution("compushady").version
    return version("compushady")


def main():
    if os.environ.get("COMPUSHADY_SMOKE_CHILD"):
        run_backend()
        return

    import compushady
    from compushady.shaders import hlsl

    here = os.path.dirname(os.path.abspath(compushady.__file__))
    if os.path.abspath(os.getcwd()).startswith(os.path.dirname(here)):
        print("warning: running next to the package sources, not the installed wheel")
    print("compushady {0} from {1}".format(installed_version(), here))
    print("python {0}".format(sys.version.split()[0]))
    print("backends: {0}".format(", ".join(compushady.available_backends())))
    lib = os.path.join(here, "lib")
    print("bundled: {0}".format(", ".join(sorted(os.listdir(lib)))))

    # DXC is loaded at run time: compiling needs no GPU
    code = hlsl.compile(SHADER)
    print("hlsl -> {0}: {1} bytes".format(compushady.get_backend().name, len(code)))

    backends = sys.argv[1:] or [None]
    failed = []
    for backend in backends:
        env = dict(os.environ, COMPUSHADY_SMOKE_CHILD="1")
        if backend:
            env["COMPUSHADY_BACKEND"] = backend
        sys.stdout.flush()  # keep the output in order with the child's
        if subprocess.call([sys.executable, os.path.abspath(__file__)], env=env) != 0:
            failed.append(backend or "default")
    if failed:
        sys.exit("FAILED: " + ", ".join(failed))
    print("smoke test passed")


if __name__ == "__main__":
    main()
