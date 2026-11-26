"""HLSL compiler (DXC). Produces DXIL or SPIR-V depending on the current backend."""
from compushady import get_backend
from compushady._native import compile_hlsl as _compile_hlsl
from compushady.backends import dxc  # noqa: F401 (legacy ``hlsl.dxc`` attribute)


def compile(source, entry_point="main", target="cs_6_0"):
    return _compile_hlsl(source, entry_point, get_backend().get_shader_binary_type(), target)
