"""ctypes declarations of compushady::utils (the compushady_utils_* C functions)."""

import ctypes

from compushady._native import _lib, _sig, _vp, _u32, _u64, _usize, _cstr, _out


class _ImageDesc(ctypes.Structure):
    _fields_ = [("width", _u32), ("height", _u32), ("channels", _u32), ("sample", _u32), ("row_pitch", _u32)]


class _ImageEncoding(ctypes.Structure):
    _fields_ = [("kind", _u32), ("quality", _u32), ("compression", _u32)]


class _WindowDesc(ctypes.Structure):
    _fields_ = [
        ("title", _cstr),
        ("width", _u32),
        ("height", _u32),
        ("resizable", _u32),
        ("visible", _u32),
        ("format", _u32),
        ("num_buffers", _u32),
        ("close_on_request", _u32),
        ("color_space", _u32),
    ]


class _InputState(ctypes.Structure):
    _fields_ = [
        ("down", _u64 * 4),
        ("pressed", _u64 * 4),
        ("released", _u64 * 4),
        ("buttons_down", _u32),
        ("buttons_pressed", _u32),
        ("buttons_released", _u32),
        ("has_mouse", _u32),
        ("mouse_x", ctypes.c_float),
        ("mouse_y", ctypes.c_float),
        ("delta_x", ctypes.c_float),
        ("delta_y", ctypes.c_float),
        ("wheel_x", ctypes.c_float),
        ("wheel_y", ctypes.c_float),
        ("focused", _u32),
        ("_pad", _u32),
    ]


class _Event(ctypes.Structure):
    _fields_ = [
        ("kind", _u32),
        ("flags", _u32),
        ("window", _u64),
        ("code", _u32),
        ("extra", _u32),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
    ]


class _Touch(ctypes.Structure):
    _fields_ = [("id", _u32), ("phase", _u32), ("x", ctypes.c_float), ("y", ctypes.c_float)]


class _GamepadInfo(ctypes.Structure):
    _fields_ = [("id", _u32), ("rumble", _u32), ("vendor_id", ctypes.c_int32), ("product_id", ctypes.c_int32), ("name", _cstr)]


class _GamepadState(ctypes.Structure):
    _fields_ = [("connected", _u32), ("down", _u32), ("pressed", _u32), ("released", _u32), ("axes", ctypes.c_float * 6)]


class _GamepadEvent(ctypes.Structure):
    _fields_ = [("kind", _u32), ("pad", _u32), ("code", _u32), ("flags", _u32), ("value", ctypes.c_float), ("_pad", _u32)]


class _HidInfo(ctypes.Structure):
    _fields_ = [
        ("path", _cstr),
        ("name", _cstr),
        ("serial", _cstr),
        ("vendor_id", ctypes.c_uint16),
        ("product_id", ctypes.c_uint16),
        ("usage_page", ctypes.c_uint16),
        ("usage", ctypes.c_uint16),
    ]


assert ctypes.sizeof(_Event) == 32 and ctypes.sizeof(_InputState) == 144
assert ctypes.sizeof(_GamepadEvent) == 24 and ctypes.sizeof(_GamepadState) == 40

class _TextureFileDesc(ctypes.Structure):
    _fields_ = [(name, _u32) for name in ("dimension", "format", "width", "height", "depth", "layers", "mips", "cube")]


_IMG = ctypes.POINTER(_ImageDesc)
_ENC = ctypes.POINTER(_ImageEncoding)

HAS_UTILS_IMAGE = hasattr(_lib, "compushady_utils_save_image")
HAS_UTILS_WINDOW = hasattr(_lib, "compushady_utils_app_create")  # absent on Android
HAS_UTILS_GAMEPAD = hasattr(_lib, "compushady_utils_gamepads_create")  # absent on Android, opt-in on Linux
HAS_UTILS_HID = hasattr(_lib, "compushady_utils_hid_open")  # absent on Android

if HAS_UTILS_IMAGE:
    _sig("compushady_utils_save_image", [_cstr, _vp, _usize, _IMG, _ENC])
    _sig("compushady_utils_save_texture", [_cstr, _vp, _ENC])
    _sig("compushady_utils_save_buffer_image", [_cstr, _vp, _u64, _IMG, _ENC])
    _sig("compushady_utils_save_binary", [_cstr, _vp])
    _sig("compushady_utils_load_image", [_cstr, _IMG, ctypes.POINTER(_vp), ctypes.POINTER(_usize)])
    _sig("compushady_utils_load_texture", [_vp, _cstr, _u32, _out])
    _sig("compushady_utils_load_texture_from", [_vp, _vp, _u32, _out])
    _sig("compushady_utils_save_texture_as", [_cstr, _vp, _u32, _u32])
    _sig("compushady_utils_texture_file_load", [_cstr, _out])
    _sig("compushady_utils_texture_file_decode", [_vp, _usize, _out])
    _sig("compushady_utils_texture_file_new", [ctypes.POINTER(_TextureFileDesc), _out])
    _sig("compushady_utils_texture_file_desc", [_vp, ctypes.POINTER(_TextureFileDesc)])
    _sig("compushady_utils_texture_file_subresource", [_vp, _u32, _u32, ctypes.POINTER(_vp), ctypes.POINTER(_usize)])
    _sig("compushady_utils_texture_file_save", [_vp, _cstr, _u32])
    _sig("compushady_utils_texture_file_free", [_vp], None)
    _sig("compushady_utils_mp4_create", [_cstr, _u32, _u32, _u32, _out])
    _sig("compushady_utils_mp4_write_frame", [_vp, _vp, _usize])
    _sig("compushady_utils_mp4_frames", [_vp, ctypes.POINTER(_u64)])
    _sig("compushady_utils_mp4_finish", [_vp])
    _sig("compushady_utils_mp4_destroy", [_vp], None)

if HAS_UTILS_WINDOW:
    _sig("compushady_utils_key_name", [_u32, ctypes.POINTER(_u32)], ctypes.c_char_p)
    _sig("compushady_utils_app_create", [_out])
    _sig("compushady_utils_app_destroy", [_vp], None)
    _sig("compushady_utils_app_create_window", [_vp, _vp, ctypes.POINTER(_WindowDesc), ctypes.POINTER(_u64)])
    _sig("compushady_utils_app_create_window2", [_vp, _vp, ctypes.POINTER(_WindowDesc), _u32, ctypes.POINTER(_u64)])
    _sig("compushady_utils_app_create_window3", [_vp, _vp, ctypes.POINTER(_WindowDesc), _u32, _u32, ctypes.POINTER(_u64)])
    _sig("compushady_utils_app_poll", [_vp, ctypes.POINTER(_u32)])
    _sig("compushady_utils_app_wait", [_vp, ctypes.c_int64, ctypes.POINTER(_u32)])
    _sig("compushady_utils_app_events", [_vp, ctypes.POINTER(ctypes.POINTER(_Event)), ctypes.POINTER(_usize)])
    _sig("compushady_utils_app_exit", [_vp])
    if hasattr(_lib, "compushady_utils_app_waker"):  # libraries built before the waker lack it
        _sig("compushady_utils_app_waker", [_vp, _out])
        _sig("compushady_utils_waker_wake", [_vp, ctypes.POINTER(_u32)])
        _sig("compushady_utils_waker_free", [_vp], None)
    # The frame callback of compushady_utils_app_run: (app, user_data) -> 0 to continue.
    FRAME_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int32, _vp, _vp)
    if hasattr(_lib, "compushady_utils_app_run"):  # libraries built before run lack it
        _sig("compushady_utils_app_run", [_vp, FRAME_CALLBACK, _vp])
    _sig("compushady_utils_window_is_open", [_vp, _u64, ctypes.POINTER(_u32)])
    _sig("compushady_utils_window_size", [_vp, _u64, ctypes.POINTER(_u32), ctypes.POINTER(_u32)])
    _sig("compushady_utils_window_surface_formats", [_vp, _u64, _vp, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)])
    _sig("compushady_utils_window_swapchain_format", [_vp, _u64, ctypes.POINTER(_u32), ctypes.POINTER(_u32)])
    _sig("compushady_utils_window_surface_present_modes", [_vp, _u64, _vp, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)])
    _sig("compushady_utils_window_present_mode", [_vp, _u64, ctypes.POINTER(_u32)])
    _sig("compushady_utils_window_wait_frame", [_vp, _u64, _u64, ctypes.POINTER(_u32)])
    _sig("compushady_utils_window_display_info", [_vp, _u64, _vp])
    _sig("compushady_utils_window_set_hdr_metadata", [_vp, _u64, _vp])
    _sig("compushady_utils_window_scale_factor", [_vp, _u64, ctypes.POINTER(ctypes.c_double)])
    _sig("compushady_utils_window_close", [_vp, _u64])
    _sig("compushady_utils_window_set_title", [_vp, _u64, _cstr])
    _sig("compushady_utils_window_set_fullscreen", [_vp, _u64, _u32])
    _sig("compushady_utils_window_set_cursor_visible", [_vp, _u64, _u32])
    _sig("compushady_utils_window_set_cursor_grab", [_vp, _u64, _u32])
    if hasattr(_lib, "compushady_utils_window_set_cursor"):  # libraries built before them lack these
        _sig("compushady_utils_window_set_cursor", [_vp, _u64, _cstr])
        _sig("compushady_utils_window_set_icon", [_vp, _u64, _vp, _u32, _u32])
        _sig("compushady_utils_window_set_theme", [_vp, _u64, _u32])
        _sig("compushady_utils_window_theme", [_vp, _u64, ctypes.POINTER(_u32)])
    if hasattr(_lib, "compushady_utils_app_clipboard_text"):
        _sig("compushady_utils_app_clipboard_text", [_vp, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(_u32)])
        _sig("compushady_utils_app_set_clipboard_text", [_vp, _cstr])
    _sig("compushady_utils_window_input", [_vp, _u64, ctypes.POINTER(_InputState)])
    _sig("compushady_utils_window_text", [_vp, _u64, ctypes.POINTER(ctypes.c_char_p)])
    _sig("compushady_utils_window_touches", [_vp, _u64, ctypes.POINTER(ctypes.POINTER(_Touch)), ctypes.POINTER(_usize)])
    _sig("compushady_utils_window_present", [_vp, _u64, _vp, _u32, _u32])
    _sig("compushady_utils_window_acquire", [_vp, _u64, _vp])
    _sig("compushady_utils_window_present_acquired", [_vp, _u64])
    _sig("compushady_utils_window_out_of_date", [_vp, _u64, _vp])
    _sig("compushady_utils_window_set_size", [_vp, _u64, _u32, _u32])

if HAS_UTILS_GAMEPAD:
    _sig("compushady_utils_gamepads_create", [_out])
    _sig("compushady_utils_gamepads_destroy", [_vp], None)
    _sig("compushady_utils_gamepads_update", [_vp])
    _sig("compushady_utils_gamepads_count", [_vp, ctypes.POINTER(_u32)])
    _sig("compushady_utils_gamepad_info", [_vp, _u32, ctypes.POINTER(_GamepadInfo)])
    _sig("compushady_utils_gamepad_state", [_vp, _u32, ctypes.POINTER(_GamepadState)])
    _sig("compushady_utils_gamepads_events", [_vp, ctypes.POINTER(ctypes.POINTER(_GamepadEvent)), ctypes.POINTER(_usize)])
    _sig("compushady_utils_gamepad_rumble", [_vp, _u32, ctypes.c_float, ctypes.c_float, _u32])

if HAS_UTILS_HID:
    _sig("compushady_utils_hid_enumerate", [_out])
    _sig("compushady_utils_hid_list_count", [_vp, ctypes.POINTER(_u32)])
    _sig("compushady_utils_hid_list_get", [_vp, _u32, ctypes.POINTER(_HidInfo)])
    _sig("compushady_utils_hid_list_destroy", [_vp], None)
    _sig("compushady_utils_hid_open", [_cstr, _out])
    _sig("compushady_utils_hid_close", [_vp], None)
    _sig("compushady_utils_hid_read", [_vp, _vp, _usize, ctypes.POINTER(_usize)])
    _sig("compushady_utils_hid_write", [_vp, _vp, _usize, ctypes.POINTER(_usize)])
    _sig("compushady_utils_hid_get_feature", [_vp, _vp, _usize, ctypes.POINTER(_usize)])
    _sig("compushady_utils_hid_send_feature", [_vp, _vp, _usize])
