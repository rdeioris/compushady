"""GLSL compute shader compiler (naga). Resources are assigned to CBV/SRV/UAV/sampler slots in binding order."""
from compushady import get_backend
from compushady._native import compile_glsl as _compile_glsl


def compile(source, entry_point="main", target="cs_6_0"):
    """``target`` is accepted for compatibility: GLSL shaders are compute shaders (``cs_*``)."""
    if not target.startswith("cs_"):
        raise ValueError("GLSL shaders can only be compute shaders (target cs_*), got %s" % target)
    return _compile_glsl(source, entry_point, get_backend().get_shader_binary_type())
