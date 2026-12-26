"""Objects of the wrong type where the library takes a native one: ctypes passes a str, bytes, an
int or any other handle as the pointer, and the library would read whatever is there."""
import unittest

import compushady
import compushady.config
from compushady import BLAS, TLAS, Buffer, Clusters, CommandList, Compute, DensityMap, DescriptorHeap, Heap, Micromap, QueueKind, Rasterizer, RayTracer, Sampler
from compushady import ShadingRateImage, Swapchain, Texture1D, Texture2D, Texture3D, TlasInstances, VideoDecoder, VideoEncoder, HEAP_DEFAULT, QUERY_OCCLUSION
from compushady.formats import R8G8B8A8_UNORM

compushady.config.set_debug(True)


class DeviceProxy(object):
    """Forwards everything to a Device, without being one."""

    def __init__(self, device):
        self._wrapped = device

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class RecordingDevice(object):
    """Only the method one constructor calls, as a test double has."""

    def create_heap(self, heap_type, size):
        return (heap_type, size)

    def sample_counts(self, format):
        return [1]


def wrong_devices():
    buffer = Buffer(16)
    return ("x", "", b"x", b"", bytearray(b"x"), 1, 0, True, 1.5, (), object(), buffer, buffer.handle, compushady.get_current_device()._as_parameter_)


class DeviceTests(unittest.TestCase):
    def refused(self, call):
        for wrong in wrong_devices():
            with self.assertRaises(TypeError) as raised:
                call(wrong)
            self.assertIn("a device is a compushady Device", str(raised.exception), repr(wrong))
            self.assertIn(type(wrong).__name__, str(raised.exception))

    def test_constructors(self):
        for name, call in (
            ("Buffer", lambda d: Buffer(16, device=d)),
            ("Texture1D", lambda d: Texture1D(4, R8G8B8A8_UNORM, device=d)),
            ("Texture2D", lambda d: Texture2D(4, 4, R8G8B8A8_UNORM, device=d)),
            ("Texture3D", lambda d: Texture3D(4, 4, 4, R8G8B8A8_UNORM, device=d)),
            ("VideoEncoder", lambda d: VideoEncoder(64, 64, device=d)),
            ("VideoDecoder", lambda d: VideoDecoder(64, 64, device=d)),
            ("Swapchain", lambda d: Swapchain(0, R8G8B8A8_UNORM, device=d)),
            ("Sampler", lambda d: Sampler(device=d)),
            ("Heap", lambda d: Heap(HEAP_DEFAULT, 65536, device=d)),
            ("DescriptorHeap", lambda d: DescriptorHeap(16, 16, device=d)),
            ("Compute", lambda d: Compute(b"", device=d)),
            ("ShadingRateImage", lambda d: ShadingRateImage(64, 64, device=d)),
            ("DensityMap", lambda d: DensityMap(4, 4, device=d)),
            ("DensityMap.adopt", lambda d: DensityMap.adopt(1, 4, 4, device=d)),
            ("Rasterizer", lambda d: Rasterizer(b"", b"", device=d)),
            ("Clusters", lambda d: Clusters(1, 3, 1, device=d)),
            ("Micromap", lambda d: Micromap([], device=d)),
            ("BLAS", lambda d: BLAS(descs=[], device=d)),
            ("TLAS", lambda d: TLAS(max_instances=1, device=d)),
            ("TlasInstances", lambda d: TlasInstances(1, device=d)),
            ("RayTracer", lambda d: RayTracer(b"", device=d)),
            ("CommandList", lambda d: CommandList(device=d)),
        ):
            with self.subTest(name):
                self.refused(call)

    def test_functions(self):
        for name, call in (
            ("get_sample_counts", lambda d: compushady.get_sample_counts(R8G8B8A8_UNORM, d)),
            ("get_format_caps", lambda d: compushady.get_format_caps(R8G8B8A8_UNORM, d)),
            ("use_device", compushady.use_device),
            ("create_cross_device_buffer", lambda d: compushady.create_cross_device_buffer(65536, [compushady.get_current_device(), d])),
            ("Buffer.adopt", lambda d: Buffer.adopt(d, b"", 16)),
            ("Texture2D.adopt", lambda d: Texture2D.adopt(d, b"", 4, 4, R8G8B8A8_UNORM)),
            ("BLAS.adopt", lambda d: BLAS.adopt(d, b"")),
            ("TLAS.adopt", lambda d: TLAS.adopt(d, b"", 1)),
        ):
            with self.subTest(name):
                current = compushady.get_current_device()
                self.refused(call)
                self.assertIs(compushady.get_current_device(), current)

    def test_imports(self):
        shared = compushady.SharedMemory.__new__(compushady.SharedMemory)
        shared._open, shared.dimension = False, 2
        self.refused(lambda d: Buffer.import_shared(shared, device=d))
        self.refused(lambda d: compushady.import_shared_texture(shared, device=d))

    def test_html_view(self):
        try:
            from compushady.html import HtmlView
        except ImportError as e:
            raise unittest.SkipTest(str(e))
        self.refused(lambda d: HtmlView(64, 64, device=d))
        self.assertTrue(HtmlView(64, 64, device=DeviceProxy(compushady.get_current_device())).update(0))

    def test_onnx_session(self):
        try:
            from compushady.onnx import Model, Session
        except ImportError as e:
            raise unittest.SkipTest(str(e))
        model = Model.__new__(Model)  # refused before the model is looked at
        self.refused(lambda d: Session(model, device=d))

    def test_utils(self):
        from compushady import utils

        if utils.HAS_UTILS_IMAGE:
            self.refused(lambda d: utils.load_texture("missing.png", device=d))
            self.refused(lambda d: utils.TextureFile(4, 4, R8G8B8A8_UNORM).to_texture(device=d))
        if utils.HAS_UTILS_WINDOW:
            app = utils.App.__new__(utils.App)  # refused before a window is made
            self.refused(lambda d: app.create_window(device=d))

    def test_none_is_the_current_device(self):
        self.assertIs(Buffer(16, device=None).device, compushady.get_current_device())

    def test_duck_typed_devices(self):
        proxy = DeviceProxy(compushady.get_current_device())
        buffer = Buffer(16, compushady.HEAP_UPLOAD, device=proxy)
        self.assertIs(buffer.device, proxy)
        readback = Buffer(16, compushady.HEAP_READBACK, device=proxy)
        buffer.upload(b"0123456789abcdef")
        commands = CommandList(device=proxy)
        commands.copy(buffer, readback)
        commands.submit().wait()
        self.assertEqual(readback.readback(), b"0123456789abcdef")
        self.assertEqual(Heap(HEAP_DEFAULT, 65536, device=RecordingDevice()).handle, (HEAP_DEFAULT, 65536))
        self.assertEqual(compushady.get_sample_counts(R8G8B8A8_UNORM, RecordingDevice()), [1])
        current = compushady.get_current_device()
        try:
            compushady.use_device(proxy)
            self.assertIs(Buffer(16).device, proxy)
        finally:
            compushady.use_device(current)


class OtherHandleTests(unittest.TestCase):
    def setUp(self):
        self.device = compushady.get_current_device()
        self.wrong = ("x", b"x", 1, 0, object(), Buffer(16), Buffer(16).handle)

    def refused(self, expected, call):
        for wrong in self.wrong:
            with self.assertRaises(TypeError) as raised:
                call(wrong)
            self.assertIn("expected a {0}, not ".format(expected), str(raised.exception), repr(wrong))

    def test_queue(self):
        queue = self.device.queue(QueueKind.MAIN)
        self.refused("CommandList", queue.submit)
        self.refused("RecordedList", queue.submit_recorded)
        self.refused("CommandList", self.device.submit)
        self.refused("RecordedList", self.device.submit_recorded)
        self.refused("Fence", queue.wait)
        self.refused("SharedTimeline", lambda t: queue.wait_shared(t, 1))
        self.refused("SharedTimeline", lambda t: queue.signal_shared(t, 1))
        # Another kind of list is a pointer to something else too.
        self.assertRaises(TypeError, queue.submit_recorded, CommandList())
        # Both the public list and its native object still go.
        queue.submit(CommandList()).wait()
        fence = queue.submit(CommandList().handle)
        queue.wait(fence)
        fence.wait()

    def test_queries(self):
        commands, buffer = CommandList(), Buffer(64)
        self.refused("Timestamps", lambda q: commands.write_timestamp(q, 0))
        self.refused("Timestamps", lambda q: commands.resolve_timestamps(q, (0, 1), buffer))
        self.refused("Queries", lambda q: commands.begin_query(q, 0))
        self.refused("Queries", lambda q: commands.end_query(q, 0))
        self.refused("Queries", lambda q: commands.resolve_queries(q, (0, 1), buffer))
        if self.device.has_occlusion_queries:
            self.assertRaises(TypeError, commands.write_timestamp, self.device.create_queries(QUERY_OCCLUSION, 1), 0)
        commands.submit().wait()


class PublicObjectTests(unittest.TestCase):
    """The public object of another kind: the ``handle`` of a SharedMemory or SharedFence is an int,
    that of the others a pointer to something else."""

    def setUp(self):
        fence = compushady.SharedFence(compushady.SHARED_FENCE_D3D12_FENCE, 0x10)
        memory = compushady.SharedMemory.__new__(compushady.SharedMemory)
        memory._open, memory.handle = False, 0x10
        self.wrong = (fence, memory, Sampler(), CommandList())

    def heap_calls(self, *calls):
        """``calls`` (name, method, arguments before the object) on a descriptor heap, where the device has them."""
        try:
            heap = DescriptorHeap(4, 4)
        except NotImplementedError:
            return ()
        return tuple((name, lambda o, method=method, first=first: getattr(heap, method)(*(first + (o,)))) for name, method, first in calls)

    def refused(self, expected, call, *others):
        for wrong in self.wrong + others:
            if type(wrong).__name__ == expected:
                continue
            with self.assertRaises(TypeError) as raised:
                call(wrong)
            self.assertIn("expected a {0}, not {1}".format(expected, type(wrong.handle).__name__), str(raised.exception))

    def test_resources(self):
        buffer, texture = Buffer(64), Texture2D(4, 4, R8G8B8A8_UNORM)
        commands = CommandList()
        for name, call in (
            ("copy_to", buffer.copy_to),
            ("copy_to_submit", buffer.copy_to_submit),
            ("resolve_to", texture.resolve_to),
            ("resolve_to_submit", texture.resolve_to_submit),
            ("Compute cbv", lambda o: Compute(b"", cbv=[o])),
            ("Compute srv", lambda o: Compute(b"", srv=[o])),
            ("Compute uav", lambda o: Compute(b"", uav=[o])),
            ("Rasterizer rtv", lambda o: Rasterizer(b"", b"", rtv=[o])),
            ("Rasterizer dsv", lambda o: Rasterizer(b"", b"", rtv=[texture], dsv=o)),
            ("RayTracer srv", lambda o: RayTracer(b"", srv=[o])),
            ("copy source", lambda o: commands.copy(o, buffer)),
            ("copy destination", lambda o: commands.copy(buffer, o)),
            ("resolve", lambda o: commands.resolve(texture, o)),
            ("generate_mips", commands.generate_mips),
            ("set_vertex_buffer", lambda o: commands.set_vertex_buffer(0, o)),
            ("set_index_buffer", commands.set_index_buffer),
            ("barrier", lambda o: commands.barrier(buffer, o)),
            ("heap_accesses", lambda o: commands.heap_accesses([(o, 0)])),
            ("begin_render", lambda o: commands.begin_render([(o, compushady.LOAD)])),
        ) + self.heap_calls(("add_cbv", "add_cbv", ()), ("add_srv", "add_srv", ()), ("add_uav", "add_uav", ()), ("set_srv", "set_srv", (0,))):
            with self.subTest(name):
                self.refused("Resource", call)
        # What was refused left the list usable.
        commands.copy(buffer, Buffer(64))
        commands.submit().wait()

    def test_others(self):
        buffer, commands = Buffer(64), CommandList()
        for expected, call in (
            ("Heap", lambda o: Buffer(64, heap=o)),
            ("Heap", lambda o: Texture2D(4, 4, R8G8B8A8_UNORM, heap=o)),
            ("Sampler", lambda o: Compute(b"", samplers=[o])),
            ("DescriptorHeap", lambda o: Compute(b"", heap=o)),
            ("Compute", lambda o: commands.dispatch(o, 1, 1, 1)),
            ("Compute", lambda o: commands.dispatch_indirect(o, buffer)),
            ("Rasterizer", lambda o: commands.draw(o, 3)),
            ("Rasterizer", lambda o: commands.clear(o)),
            ("RayTracer", lambda o: commands.dispatch_rays(o, 1, 1, 1)),
            ("Blas", lambda o: commands.build_blas(o, [])),
        ) + self.heap_calls(("Sampler", "add_sampler", ()), ("Sampler", "set_sampler", (0,))):
            with self.subTest(expected):
                self.refused(expected, call, buffer)
        commands.submit().wait()

    def test_instances(self):
        try:
            tlas, instances, buffer = TLAS(max_instances=1), TlasInstances(1), Buffer(64)
        except NotImplementedError as e:
            raise unittest.SkipTest(str(e))
        for name, call in (
            ("build", lambda o: tlas.build([o])),
            ("write", lambda o: instances.write([o])),
            ("write_range", lambda o: instances.write_range(0, [o])),
        ):
            with self.subTest(name):
                self.refused("Blas", call, buffer, tlas)

    def test_modules(self):
        try:
            from compushady.html import HtmlView
        except ImportError:
            pass
        else:
            view, texture = HtmlView(64, 64), Texture2D(64, 64, R8G8B8A8_UNORM)
            view.update(0)
            self.refused("Resource", view.render_to)
            self.refused("Resource", lambda o: view.draw(CommandList(), o))
            self.refused("CommandList", lambda o: view.draw(o, texture))
        from compushady import utils

        if utils.HAS_UTILS_IMAGE:
            self.refused("Resource", lambda o: utils.save_texture("never.png", o))
            self.refused("Resource", lambda o: utils.save_binary("never.bin", o))
            self.refused("Resource", lambda o: utils.save_buffer_image("never.png", o, 1, 1, 4))


if __name__ == "__main__":
    unittest.main()
