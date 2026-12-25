"""Which native calls keep the GIL (compushady._native._HOLD_GIL), and that a call that keeps it
stays fast while another Python thread is busy.

A call that releases the GIL has to get it back when it returns: with another thread running
Python, that takes up to the switch interval (5 ms). GilTest needs no GPU (it calls
compushady_fence_is_done on NULL); RecordedSubmitTest times RecordedList.submit on the device.

    python -m unittest test_gil.GilTest            # no GPU
    python -m unittest test_gil.RecordedSubmitTest # a device
"""
import ctypes
import os
import subprocess
import sys
import threading
import time
import unittest

from compushady import _native

# their functions are declared on import
try:
    import compushady.html  # noqa: F401
except ImportError:
    pass
try:
    import compushady.onnx  # noqa: F401
except ImportError:
    pass
import compushady.utils  # noqa: F401


def holds_gil(function):
    return bool(function._flags_ & ctypes._FUNCFLAG_PYTHONAPI)


class Busy(object):
    """Another Python thread running Python for as long as the block lasts."""

    def __enter__(self):
        self.stop = threading.Event()

        def spin():
            n = 0
            while not self.stop.is_set():
                n += 1

        self.thread = threading.Thread(target=spin)
        self.thread.daemon = True
        self.thread.start()
        time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def timed(call, n):
    """Each call's time in seconds, sorted."""
    clock = time.perf_counter
    samples = []
    for _ in range(n):
        t = clock()
        call()
        samples.append(clock() - t)
    samples.sort()
    return samples


def median(samples):
    return samples[len(samples) // 2]


def report(name, samples):
    sys.stderr.write(
        "\n  {0}: median {1:.1f} us, max {2:.1f} us, {3} calls {4:.2f} ms".format(
            name, median(samples) * 1e6, samples[-1] * 1e6, len(samples), sum(samples) * 1e3
        )
    )


def declared(short):
    """The function compushady_<short> as _sig declared it, or None (not in this library)."""
    return _native._lib.__dict__.get("compushady_" + short)


class GilTest(unittest.TestCase):
    def test_declared_as_listed(self):
        checked = 0
        for name, function in list(_native._lib.__dict__.items()):
            if name.startswith("compushady_") and isinstance(function, ctypes._CFuncPtr):
                self.assertEqual(holds_gil(function), _native._holds_gil(name), name)
                checked += 1
        self.assertGreater(checked, 300)

    def test_every_listed_name_is_a_function(self):
        for short in _native._HOLD_GIL | _native._RELEASE_GIL:
            if short.startswith(("html_", "onnx_", "utils_")):
                continue  # not in every build
            self.assertIsNotNone(declared(short), short)

    def test_fast_calls_hold(self):
        for short in (
            "fence_is_done",
            "fence_free",
            "device_submit_recorded",
            "queue_submit_recorded",
            "device_submit",
            "command_list_dispatch",
            "command_list_draw",
            "command_list_copy",
            "command_list_barrier",
            "command_list_set_label",
            "resource_upload",
            "device_has_reusable_lists",
            "last_error",
        ):
            self.assertTrue(holds_gil(declared(short)), short)

    def test_long_calls_release(self):
        for short in (
            "fence_wait",
            "device_wait_idle",
            "swapchain_present",
            "swapchain_wait_frame",
            "swapchain_acquire",
            "resource_readback",
            "resource_copy_to",
            "compute_dispatch",
            "compile_hlsl",
            "compile_hlsl_with",  # calls back into Python for includes
            "device_create_compute2",
            "device_create_buffer",
            "device_list_create",
            "device_free",
            "resource_free",
            "video_encoder_encode",
            "video_decoder_decode",
            "command_list_finish",
            "command_list_build_tlas",
        ):
            self.assertFalse(holds_gil(declared(short)), short)
        for short in (
            "html_load",
            "html_update",
            "html_draw",
            "html_render_to",
            "html_set_inner_html",
            "onnx_model_load",
            "onnx_session_create",
            "onnx_session_run",  # waits
            "onnx_session_free",
            "onnx_texture_to_tensor_create",
            "onnx_tensor_to_texture_create",
            "utils_mp4_write_frame",
            "utils_mp4_finish",
            "utils_load_image",
            "utils_app_run",  # calls back into Python every frame
            "utils_app_wait",
            "utils_window_present",
        ):
            if declared(short) is not None:
                self.assertFalse(holds_gil(declared(short)), short)

    def test_onnx_records_hold(self):
        if declared("onnx_session_run_submit") is None:
            self.skipTest("a library without ONNX models")
        for short in ("onnx_session_run_submit", "onnx_session_record", "onnx_texture_to_tensor_record", "onnx_texture_to_tensor_set_texture"):
            self.assertTrue(holds_gil(declared(short)), short)

    def test_html_edits_hold(self):
        if declared("html_set_text") is None:
            self.skipTest("a library without HTML pages")
        for short in ("html_set_text", "html_set_style", "html_set_attribute", "html_query", "html_pointer_move", "html_poll_events"):
            self.assertTrue(holds_gil(declared(short)), short)

    def test_large_uploads_release(self):
        self.assertTrue(holds_gil(_native._lib.compushady_resource_upload))
        self.assertFalse(holds_gil(_native._upload_releasing))
        self.assertFalse(holds_gil(_native._upload2d_releasing))
        self.assertEqual(_native._upload_releasing.argtypes, _native._lib.compushady_resource_upload.argtypes)

    def test_release_everywhere(self):
        script = "import ctypes; from compushady import _native as n; print(sum(1 for f in n._lib.__dict__.values() if isinstance(f, ctypes._CFuncPtr) and f._flags_ & ctypes._FUNCFLAG_PYTHONAPI))"
        env = dict(os.environ, COMPUSHADY_GIL="release")
        out = subprocess.check_output([sys.executable, "-c", script], env=env)
        self.assertEqual(out.strip(), b"0")

    def test_same_library(self):
        self.assertEqual(_native._lib_gil._handle, _native._lib._handle)

    def test_held_call_with_a_busy_thread(self):
        is_done = _native._lib.compushady_fence_is_done
        self.assertTrue(holds_gil(is_done))
        self.assertEqual(is_done(None), 1)  # NULL: done, and no GPU anywhere
        alone = timed(lambda: is_done(None), 1000)
        with Busy():
            held = timed(lambda: is_done(None), 1000)
            releasing = _native._releasing("compushady_fence_is_done")
            released = timed(lambda: releasing(None), 40)
        report("fence_is_done alone", alone)
        report("fence_is_done, GIL held, busy thread", held)
        report("fence_is_done, GIL released, busy thread", released)
        # Released, most calls wait for the switch interval; held, none does.
        self.assertLess(median(held), 50e-6)
        self.assertLess(sum(held), 0.1)


COUNT = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(1, 1, 1)]
void main() { data[0] += 1; }
"""


class RecordedSubmitTest(unittest.TestCase):
    def test_submit_with_a_busy_thread(self):
        import compushady
        import compushady.config
        from compushady import Buffer, CommandList, Compute
        from compushady.shaders import hlsl

        compushady.config.set_debug(False)
        device = compushady.get_current_device()
        if not device.has_reusable_lists:
            self.skipTest("no reusable lists on {0}".format(device.name))
        data = Buffer(4, stride=4)
        cl = CommandList(reusable=True)
        cl.dispatch(Compute(hlsl.compile(COUNT), uav=[data]), 1, 1, 1)
        recorded = cl.finish()

        def run(n):
            """Each submit's time (the fence is waited for outside it: the list's own
            copy is free at every submit, so none is replayed)."""
            samples = []
            clock = time.perf_counter
            for _ in range(n):
                t = clock()
                fence = recorded.submit()
                samples.append(clock() - t)
                fence.wait()
            samples.sort()
            return samples

        run(20)
        alone = run(200)
        with Busy():
            busy = run(200)
        report("RecordedList.submit alone", alone)
        report("RecordedList.submit, busy thread", busy)
        # Releasing the GIL, the median was the switch interval (5 ms) on Linux.
        self.assertLess(median(busy), 0.001)


if __name__ == "__main__":
    unittest.main()
