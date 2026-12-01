import os
import struct
import subprocess
import sys
import tempfile
import unittest

from compushady import HEAP_READBACK, Buffer, Compute, ShaderError
from compushady._native import reflect
from compushady.shaders import hlsl, wgsl
import compushady.config

compushady.config.set_debug(True)

VALUE_SHADER = """RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef EXTRA
    output[0] = VALUE + 100;
#else
    output[0] = VALUE;
#endif
}
"""

INCLUDING = """#include "lib/a.hlsl"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = A() * 100 + B() * 10 + 1; }
"""

FILES = {"lib/a.hlsl": '#include "b.hlsl"\nuint A() { return 2; }\n', "lib/b.hlsl": "uint B() { return 3; }\n"}

# The error is on line 7, column 5.
BROKEN = """RWStructuredBuffer<uint> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = 1;
    missing = 2;
}
"""

EXTRA_SHADER = """#ifdef USE_EXTRA
StructuredBuffer<uint> extra : register(t0);
#endif
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
#ifdef USE_EXTRA
    output[0] = extra[0];
#else
    output[0] = 1;
#endif
}
"""


def run(shader):
    out = Buffer(4, stride=4)
    readback = Buffer(4, HEAP_READBACK)
    Compute(shader, uav=[out]).dispatch(1, 1, 1)
    out.copy_to(readback)
    return struct.unpack("I", readback.readback())[0]


class CompileOptionsTests(unittest.TestCase):
    def test_defines(self):
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": "7"})), 7)
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines=[("VALUE", 9)])), 9)
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": 5, "EXTRA": ""})), 105)
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": 5, "EXTRA": None})), 105)

    def test_includes_dict(self):
        self.assertEqual(run(hlsl.compile(INCLUDING, includes=FILES)), 231)

    def test_includes_callable(self):
        asked = []

        def resolve(path):
            asked.append(path)
            return FILES.get(path)

        self.assertEqual(run(hlsl.compile(INCLUDING, includes=resolve)), 231)
        self.assertIn("lib/b.hlsl", asked)

    def test_includes_callable_raising(self):
        # An exception in the resolver can't cross the C callback: the include is not found.
        def resolve(path):
            raise RuntimeError("boom")

        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(INCLUDING, includes=resolve)
        self.assertEqual(ctx.exception.diagnostics[0].severity, "error")

    def test_include_dirs(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "lib"))
            for path, text in FILES.items():
                with open(os.path.join(root, *path.split("/")), "w") as f:
                    f.write(text)
            self.assertEqual(run(hlsl.compile(INCLUDING, include_dirs=[root])), 231)

    def test_diagnostics(self):
        with self.assertRaises(ValueError) as ctx:
            hlsl.compile(BROKEN, name="pass.hlsl")
        error = ctx.exception
        self.assertIsInstance(error, ShaderError)
        self.assertIn("missing", str(error))
        d = error.diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("pass.hlsl", 7, 5, "error"))

    def test_missing_include(self):
        files = {"lib/a.hlsl": 'uint A() { return 2; }\n#include "missing.hlsl"\n'}
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(INCLUDING, includes=files)
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.severity), ("lib/a.hlsl", 2, "error"))

    def test_line_directive(self):
        # Spec §6.4: `#line` remaps the location of code after it.
        source = 'RWStructuredBuffer<uint> output : register(u0);\n#line 1 "override.hlsl"\n[numthreads(1, 1, 1)]\nvoid main()\n{   missing = 2; }\n'
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source)
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("override.hlsl", 3, 5, "error"))

    def test_include_chain_note(self):
        # Spec §6.4: an error inside an include, plus a note for the including line.
        source = """#include "lib/bad.hlsl"
RWStructuredBuffer<uint> output : register(u0);
[numthreads(1, 1, 1)]
void main() { output[0] = Bad(); }
"""
        files = {"lib/bad.hlsl": "uint Bad()\n{\n    return missing;\n}\n"}
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source, name="main.hlsl", includes=files)
        diagnostics = ctx.exception.diagnostics
        d = diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("lib/bad.hlsl", 3, 12, "error"))
        self.assertTrue(any(n.severity == "note" and n.file == "main.hlsl" and n.line == 1 for n in diagnostics), diagnostics)

    def test_warnings_as_errors(self):
        # Spec §6.4: a shader that only warns (implicit truncation, line 6) compiles, and fails with -WX.
        source = """RWStructuredBuffer<float2> output : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    float4 v = float4(1, 2, 3, 4);
    float2 t = v;
    output[0] = t;
}
"""
        hlsl.compile(source)
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source, warnings_as_errors=True)
        self.assertTrue(any(d.severity == "error" and d.line == 6 for d in ctx.exception.diagnostics), ctx.exception.diagnostics)

    def test_wgsl_error(self):
        source = "@compute @workgroup_size(1)\nfn main() {\n    let x = ;\n}\n"
        with self.assertRaises(ShaderError) as ctx:
            wgsl.compile(source)
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.column, d.severity), ("<source>", 3, source.splitlines()[2].index(";") + 1, "error"))

    def test_reflection_under_defines(self):
        self.assertIn("extra", reflect(hlsl.compile(EXTRA_SHADER, defines={"USE_EXTRA": ""})))
        self.assertNotIn("extra", reflect(hlsl.compile(EXTRA_SHADER)))

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            hlsl.compile(VALUE_SHADER, defines={"VALUE": 1}, optimization=7)
        with self.assertRaises(ValueError):
            hlsl.compile(VALUE_SHADER, defines={"VALUE": 1}, spirv_env="vulkan9")

    def test_missing_dxc(self):
        # DXC is loaded once per process: try the missing library in a fresh interpreter.
        script = (
            "import compushady\n"
            "from compushady.shaders import hlsl\n"
            "try:\n"
            "    hlsl.compile('[numthreads(1, 1, 1)] void main() {}')\n"
            "except compushady.ShaderError:\n"
            "    print('ShaderError')\n"
            "except ValueError:\n"
            "    print('ValueError')\n"
        )
        missing = os.path.join(tempfile.gettempdir(), "compushady-no-such-dir", "dxcompiler")
        env = dict(os.environ, COMPUSHADY_DXC_PATH=missing)
        out = subprocess.run([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(out.stdout.decode().strip(), "ValueError", out.stderr.decode())


if __name__ == "__main__":
    unittest.main()
