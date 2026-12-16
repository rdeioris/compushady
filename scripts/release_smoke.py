"""Smoke test for an installed compushady wheel (used by scripts/release.py).

Runs outside the source tree, against whatever `import compushady` finds. Checks that the
native library and the bundled DXC load, then runs a compute dispatch on every backend given
on the command line (default: the platform default). With compushady-html installed, also
draws a page on each. Python 3.6 compatible, no numpy.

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
    html = run_html() if has_html() else "no compushady-html"
    print("  {0}: {1} OK, {2}".format(compushady.get_backend().name, device.name, html))


def has_html():
    try:
        import compushady_html  # noqa: F401
    except ImportError:
        return False
    return True


def run_html():
    """A page with a red box on a blue texture; an ImportError here is a failure."""
    from compushady import Buffer, Texture2D, HEAP_READBACK
    from compushady.formats import R8G8B8A8_UNORM
    from compushady.html import HtmlView

    view = HtmlView(32, 16)
    view.load_html("<body style='margin:0'><div style='width:8px;height:8px;background:#f00'></div>")
    view.update()
    target = Texture2D(32, 16, R8G8B8A8_UNORM)
    view.render_to(target, clear=(0, 0, 1, 1))
    readback = Buffer(target.size, HEAP_READBACK)
    target.copy_to(readback)
    data = readback.readback()
    inside, outside = data[4 * 4:5 * 4], data[20 * 4:21 * 4]
    if inside != b"\xff\x00\x00\xff" or outside != b"\x00\x00\xff\xff":
        sys.exit("wrong HTML pixels: {0!r} {1!r}".format(inside, outside))
    return "HTML OK"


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
