import os
import struct
import subprocess
import sys
import tempfile
import unittest

from compushady import HEAP_READBACK, HEAP_UPLOAD, SHADER_BINARY_TYPE_SPIRV, Buffer, Compute, ShaderError
from compushady._native import compile_hlsl, reflect
from compushady.shaders import hlsl, wgsl
import compushady
import compushady.config

compushady.config.set_debug(True)

# OpCapability Float16, as SPIR-V words.
OP_CAPABILITY_FLOAT16 = struct.pack("<II", (2 << 16) | 17, 9)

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
        d = ctx.exception.diagnostics[0]
        self.assertEqual((d.file, d.line, d.severity), ("<source>", 1, "error"))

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
        bad = [
            dict(optimization=7),
            dict(optimization=True),
            dict(optimization=2.0),
            dict(spirv_env="vulkan9"),
            dict(spirv_env=["vulkan1.2"]),
            dict(spirv_env={}),
            dict(hlsl_version=-1),
            dict(hlsl_version="2021"),
            dict(includes={"a.hlsl": b"uint A() { return 2; }"}),
            dict(includes={"a.hlsl": None}),
            dict(includes={1: "uint A() { return 2; }"}),
        ]
        for options in bad:
            with self.assertRaises(ValueError, msg=repr(options)):
                hlsl.compile(VALUE_SHADER, defines={"VALUE": 1}, **options)

    # Each tail field of the C options struct with an effect of its own: a guard against the
    # ctypes declaration drifting from the C one.
    def test_hlsl_version(self):
        source = "template<typename T> T twice(T x) { return x * 2; }\nRWStructuredBuffer<uint> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0] = twice(21u); }\n"
        self.assertEqual(run(hlsl.compile(source, hlsl_version=2021)), 42)
        with self.assertRaises(ShaderError) as ctx:
            hlsl.compile(source, hlsl_version=2018)
        self.assertEqual(ctx.exception.diagnostics[0].line, 1)

    def test_enable_16bit_types(self):
        source = "struct Half2 { float16_t2 v; };\nRWStructuredBuffer<Half2> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0].v = float16_t2(0.5, 1.5); }\n"
        with self.assertRaises(ShaderError):
            compile_hlsl(source, "main", SHADER_BINARY_TYPE_SPIRV, "cs_6_2")
        spirv = compile_hlsl(source, "main", SHADER_BINARY_TYPE_SPIRV, "cs_6_2", dict(enable_16bit_types=True))
        self.assertIn(OP_CAPABILITY_FLOAT16, bytes(spirv))
        try:
            value = run(hlsl.compile(source, target="cs_6_2", enable_16bit_types=True))
        except NotImplementedError as e:
            self.skipTest("no 16-bit shader types: {0}".format(e))
        # f16 0.5 = 0x3800, 1.5 = 0x3E00
        self.assertEqual(value, 0x3E003800)

    def test_debug_info(self):
        # SPIR-V for Vulkan 1.2 carries the extended debug info only with debug_info.
        plain = compile_hlsl(VALUE_SHADER, "main", SHADER_BINARY_TYPE_SPIRV, "cs_6_0", dict(defines={"VALUE": 1}, spirv_env="vulkan1.2"))
        debug = compile_hlsl(VALUE_SHADER, "main", SHADER_BINARY_TYPE_SPIRV, "cs_6_0", dict(defines={"VALUE": 1}, spirv_env="vulkan1.2", debug_info=True))
        self.assertNotIn(b"NonSemantic.Shader.DebugInfo", bytes(plain))
        self.assertIn(b"NonSemantic.Shader.DebugInfo", bytes(debug))
        if compushady.get_backend().name == "wgpu":
            self.skipTest("naga's SPIR-V front end does not take SPIR-V debug info")
        self.assertEqual(run(hlsl.compile(VALUE_SHADER, defines={"VALUE": 7}, debug_info=True)), 7)

    def test_row_major(self):
        # The constant holds 0..15; mul(m, (1, 0, 0, 0)) is the matrix's first column.
        source = "cbuffer Params : register(b0) { float4x4 m; };\nRWStructuredBuffer<float4> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { output[0] = mul(m, float4(1, 0, 0, 0)); }\n"
        params = Buffer(256, HEAP_UPLOAD)
        params.upload(struct.pack("16f", *range(16)))

        def first_column(shader):
            out = Buffer(16, stride=16)
            readback = Buffer(16, HEAP_READBACK)
            Compute(shader, cbv=[params], uav=[out]).dispatch(1, 1, 1)
            out.copy_to(readback)
            return struct.unpack("4f", readback.readback())

        self.assertEqual(first_column(hlsl.compile(source)), (0, 1, 2, 3))
        self.assertEqual(first_column(hlsl.compile(source, row_major=True)), (0, 4, 8, 12))

    def test_spirv_env(self):
        # The SPIR-V header's version word: 1.3 for Vulkan 1.1, 1.5 for 1.2, 1.6 for 1.3.
        for env, version in (("vulkan1.1", 0x10300), ("vulkan1.2", 0x10500), ("vulkan1.3", 0x10600)):
            spirv = compile_hlsl(VALUE_SHADER, "main", SHADER_BINARY_TYPE_SPIRV, "cs_6_0", dict(defines={"VALUE": 1}, spirv_env=env))
            self.assertEqual(struct.unpack_from("<I", bytes(spirv), 4)[0], version, env)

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
