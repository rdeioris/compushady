"""Compatibility shim for the legacy ``compushady.backends.dxc`` module."""
from compushady._native import compile_hlsl as _compile_hlsl


def compile(source, entry_point, shader_binary_type, target="cs_6_0"):
    return bytes(_compile_hlsl(source, entry_point, shader_binary_type, target))
