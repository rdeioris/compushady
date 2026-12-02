import os

from compushady._native import default_backend as _default_backend

debug = False
breadcrumbs = os.environ.get("COMPUSHADY_BREADCRUMBS") == "1"
wanted_backend = os.environ.get("COMPUSHADY_BACKEND") or _default_backend()


def set_backend(backend_name):
    global wanted_backend
    wanted_backend = backend_name


def set_debug(enable):
    global debug
    debug = enable


def set_breadcrumbs(enable):
    """Record breadcrumbs so ``DeviceLost.report`` says what the GPU was doing (set before the
    first device is used; costs a little per command list)."""
    global breadcrumbs
    breadcrumbs = enable
