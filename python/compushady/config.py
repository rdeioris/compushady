import os

from compushady._native import default_backend as _default_backend

debug = False
wanted_backend = os.environ.get("COMPUSHADY_BACKEND") or _default_backend()


def set_backend(backend_name):
    global wanted_backend
    wanted_backend = backend_name


def set_debug(enable):
    global debug
    debug = enable
