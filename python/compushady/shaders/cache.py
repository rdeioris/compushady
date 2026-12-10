"""The shader cache: compiled shaders kept on disk, so each one is compiled once per machine.

Every compile (HLSL through DXC, WGSL and GLSL through naga, SPIR-V to MSL or GLSL) is looked
up by a hash of everything its output depends on: the source, the entry point, the target, the
options, the files it includes and the compilers themselves. The cache is on by default, in
the platform's cache directory (``%LOCALAPPDATA%\\compushady\\cache``,
``~/Library/Caches/compushady``, ``~/.cache/compushady``); ``COMPUSHADY_CACHE_DIR`` names
another one, ``COMPUSHADY_CACHE=0`` turns it off and ``COMPUSHADY_CACHE_MAX_MB`` sets its size
cap (256 by default; the least recently used entries are deleted first). The functions here do
the same from code, and win over the environment.

In a source checkout of compushady itself the cache is off unless ``COMPUSHADY_CACHE=1`` (or
``set_enabled``/``set_dir``) asks for it, so its test suite always runs the compilers."""
from compushady import _native


def stats():
    """``ShaderCacheStats(hits, misses, entries, bytes)``: compiles this process answered from
    the cache, compiles that found no usable entry, and the entries of the cache directory with
    their size in bytes."""
    return _native.shader_cache_stats()


def clear():
    """Delete every entry."""
    _native.shader_cache_clear()


def get_dir():
    """The cache directory, or None while the cache is off."""
    return _native.shader_cache_dir()


def set_dir(path):
    """Use ``path`` as the cache directory and turn the cache on."""
    _native.shader_cache_set_dir(path)


def set_enabled(enabled):
    """Turn the cache on or off, whatever ``COMPUSHADY_CACHE`` says."""
    _native.shader_cache_set_enabled(enabled)


def get_max_size():
    """The size cap in bytes."""
    return _native.shader_cache_max_size()


def set_max_size(size):
    """Set the size cap in bytes: past it, the least recently used entries are deleted."""
    _native.shader_cache_set_max_size(size)
