"""WGSL compiler (naga). Resources are assigned to CBV/SRV/UAV/sampler slots in binding order."""
from compushady import get_backend
from compushady._native import compile_wgsl as _compile_wgsl


def compile(source, entry_point="main", target=None, overrides=None):
    """``target`` is accepted for compatibility and ignored: WGSL entry points declare their stage.

    ``overrides``: values for the ``override`` declarations of the source, ``{name: value}``
    (an override with an ``@id`` is named by its number), the others taking their defaults.
    They are WGSL's pipeline constants, resolved now: one source gives a shader per set of
    values. An override without a value or a default, a name the shader does not declare or
    a value its type cannot hold raises ``ShaderError``."""
    return _compile_wgsl(source, entry_point, get_backend().get_shader_binary_type(), overrides)
