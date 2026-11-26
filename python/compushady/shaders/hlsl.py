"""HLSL compiler (DXC). Produces DXIL or SPIR-V depending on the current backend."""
from compushady import get_backend
from compushady._native import compile_hlsl as _compile_hlsl
from compushady.backends import dxc  # noqa: F401 (legacy ``hlsl.dxc`` attribute)


def compile(source, entry_point="main", target=None, target_type=0):
    """Compile for the current backend. ``target_type=SHADER_TARGET_TYPE_LIB`` (or a
    ``lib_6_x`` target) makes a ray tracing shader library (every ``[shader("...")]``)."""
    if target is None:
        target = "lib_6_3" if target_type == 1 else "cs_6_0"
    if target.startswith("lib_"):
        entry_point = ""
    return _compile_hlsl(source, entry_point, get_backend().get_shader_binary_type(), target)
