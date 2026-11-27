"""WGSL compiler (naga). Resources are assigned to CBV/SRV/UAV/sampler slots in binding order."""
from compushady import get_backend
from compushady._native import compile_wgsl as _compile_wgsl


def compile(source, entry_point="main", target=None):
    """``target`` is accepted for compatibility and ignored: WGSL entry points declare their stage."""
    return _compile_wgsl(source, entry_point, get_backend().get_shader_binary_type())
