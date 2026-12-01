"""HLSL compiler (DXC). Produces DXIL or SPIR-V depending on the current backend."""
from compushady import get_backend
from compushady._native import compile_hlsl as _compile_hlsl
from compushady.backends import dxc  # noqa: F401 (legacy ``hlsl.dxc`` attribute)


def compile(source, entry_point="main", target=None, target_type=0, *, defines=None, include_dirs=None, includes=None,
            name=None, hlsl_version=0, enable_16bit_types=False, optimization=3, debug_info=False,
            warnings_as_errors=False, row_major=False, spirv_env=None):
    """Compile for the current backend. ``target_type=SHADER_TARGET_TYPE_LIB`` (or a
    ``lib_6_x`` target) makes a ray tracing shader library (every ``[shader("...")]``).

    ``defines`` is a dict or a list of pairs (None or "" defines the name without a value);
    ``includes`` is a dict ``{path: text}`` or a callable ``path -> text or None``;
    ``include_dirs`` are tried in order after it; ``name`` is the main file's name in error
    messages (includes resolve relative to it). An ``includes`` callable is called again when the
    shader is reflected (it is compiled again then). ``optimization`` is 0..3, ``spirv_env`` one of
    "vulkan1.1", "vulkan1.2", "vulkan1.3". Errors raise ``compushady.ShaderError``."""
    if target is None:
        target = "lib_6_3" if target_type == 1 else "cs_6_0"
    if target.startswith("lib_"):
        entry_point = ""
    options = dict(defines=defines, include_dirs=include_dirs, includes=includes, name=name, hlsl_version=hlsl_version,
                   enable_16bit_types=enable_16bit_types, optimization=optimization, debug_info=debug_info,
                   warnings_as_errors=warnings_as_errors, row_major=row_major, spirv_env=spirv_env)
    return _compile_hlsl(source, entry_point, get_backend().get_shader_binary_type(), target, options)
