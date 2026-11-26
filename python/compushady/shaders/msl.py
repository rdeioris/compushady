"""Metal Shading Language: wrap MSL source for the Metal backend.

``grid`` is the threadgroup size (Metal does not embed it in the shader).
"""
from compushady._native import Shader as _Shader

SHADER_BINARY_TYPE_MSL = 3


def compile(source, grid, entry_point="main"):
    blob = _Shader(source.encode("utf8") if isinstance(source, str) else bytes(source))
    blob.binary_type = SHADER_BINARY_TYPE_MSL
    blob.entry_point = entry_point
    blob.workgroup_size = tuple(grid)
    return blob
