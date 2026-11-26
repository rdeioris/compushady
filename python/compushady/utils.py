import platform
from compushady import Swapchain
from compushady.formats import B8G8R8A8_UNORM, R8G8B8A8_UNORM


def create_swapchain_from_glfw(window, format=B8G8R8A8_UNORM, num_buffers=3):
    import glfw

    if platform.system() == "Windows":
        swapchain = Swapchain(glfw.get_win32_window(window), format, 2)
    elif platform.system() == "Darwin":
        from compushady.backends.metal import create_metal_layer

        ca_metal_layer = create_metal_layer(glfw.get_cocoa_window(window), format)
        swapchain = Swapchain(ca_metal_layer, format, num_buffers)
    else:
        swapchain = Swapchain(
            (glfw.get_x11_display(), glfw.get_x11_window(window)),
            format,
            num_buffers,
        )
    return swapchain


def load_image(filename):
    from PIL import Image

    rgba = Image.open(filename).convert("RGBA")
    return (rgba.tobytes(), *rgba.size)


def create_swapchain_kms(format=R8G8B8A8_UNORM, num_buffers=3, card_fd=-1, width=0, height=0):
    """A swapchain presenting straight to a display through DRM/KMS (Linux console, no X11 or
    Wayland), Vulkan backend. ``card_fd`` -1 picks the first DRM card with a connected output;
    ``width``/``height`` 0 use the display's preferred mode. Only one program can drive the
    display (DRM master) at a time."""
    return Swapchain(("drm", card_fd, 0), format, num_buffers, width=width, height=height)
