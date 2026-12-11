"""The metal backend (implemented in Rust, see compushady._native)."""
from compushady._native import Backend as _Backend

_backend = _Backend("metal")

name = _backend.name
get_discovered_devices = _backend.get_discovered_devices
open_device = _backend.open_device
get_shader_binary_type = _backend.get_shader_binary_type
enable_debug = _backend.enable_debug
enable_breadcrumbs = _backend.enable_breadcrumbs


def create_metal_layer(window_or_view, format=None):
    """A CAMetalLayer attached to an NSWindow's content view (or to an NSView), as the legacy
    module offered it for glfw/pyglet/Qt windows. Pass the result to ``compushady.Swapchain``."""
    from compushady._native import create_metal_layer as _create

    return _create(window_or_view)
