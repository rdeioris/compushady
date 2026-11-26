"""Compatibility shim for the legacy ``compushady.backends.dxc`` module."""
from compushady._native import compile_hlsl as _compile_hlsl

SHADER_BINARY_TYPE_MSL = 3


def compile(source, entry_point, shader_binary_type, target="cs_6_0"):
    """HLSL to the given binary type. MSL returns ``(msl, (x, y, z))`` like the legacy module
    (the threadgroup size Metal needs at dispatch); every other type returns bytes."""
    blob = _compile_hlsl(source, entry_point, shader_binary_type, target)
    if shader_binary_type == SHADER_BINARY_TYPE_MSL:
        return bytes(blob), tuple(blob.workgroup_size)
    return bytes(blob)
