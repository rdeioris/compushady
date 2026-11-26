"""GLSL compute shader compiler (naga). Resources are assigned to CBV/SRV/UAV/sampler slots in binding order."""
from compushady import get_backend
from compushady._native import compile_glsl as _compile_glsl


def compile(source, entry_point="main"):
    return _compile_glsl(source, entry_point, get_backend().get_shader_binary_type())
