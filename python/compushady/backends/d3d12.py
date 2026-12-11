"""The d3d12 backend (implemented in Rust, see compushady._native)."""
from compushady._native import Backend as _Backend

_backend = _Backend("d3d12")

name = _backend.name
get_discovered_devices = _backend.get_discovered_devices
open_device = _backend.open_device
get_shader_binary_type = _backend.get_shader_binary_type
enable_debug = _backend.enable_debug
enable_breadcrumbs = _backend.enable_breadcrumbs
