"""Shader compilers.

Every ``compile()`` returns a :class:`ShaderBlob` (a ``bytes`` subclass) targeting the current
backend's binary format, with ``entry_point``, ``workgroup_size`` and ``binary_type`` attached.
"""
from compushady._native import Shader as ShaderBlob  # noqa: F401
