import gc
import os
import struct
import tempfile
import threading
import unittest
import weakref

import compushady
import compushady.config
from compushady import HEAP_READBACK, HEAP_UPLOAD, PLANE_UV, PLANE_Y, Buffer, CommandList, Compute, Device, QueueKind, Texture2D
from compushady._native import Backend, _lib
from compushady.formats import NV12, R8G8B8A8_UNORM, R32G32B32A32_FLOAT
from compushady.shaders import wgsl

try:
    import numpy
except ImportError:
    numpy = None

try:
    from compushady.onnx import Model, Operator, Placement, Session, TensorToTexture, TextureToTensor, ValueInfo
except ImportError:
    Model = None

compushady.config.set_debug(True)


# A writer of small ONNX files: protobuf fields by number, so that the tests need no package.
def varint(value):
    value &= (1 << 64) - 1
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def number(field, value):
    return varint(field << 3) + varint(value)


def data(field, value):
    value = value.encode("utf8") if isinstance(value, str) else value
    return varint(field << 3 | 2) + varint(len(value)) + value


def value_info(name, shape, element_type=1):
    """A str in `shape` is a dimension the model leaves open."""
    dims = b"".join(data(1, data(2, d) if isinstance(d, str) else number(1, d)) for d in shape)
    return data(1, name) + data(2, data(1, number(1, element_type) + data(2, dims)))


def node(op, inputs, outputs, domain="", **ints):
    out = b"".join(data(1, i) for i in inputs) + b"".join(data(2, o) for o in outputs)
    out += data(3, op + "_" + outputs[0]) + data(4, op) + data(7, domain)
    return out + b"".join(data(5, data(1, k) + number(3, v) + number(20, 2)) for k, v in sorted(ints.items()))


def floats(name, shape, values):
    return b"".join(number(1, d) for d in shape) + number(2, 1) + data(8, name) + data(9, struct.pack("<{0}f".format(len(values)), *values))


def onnx_file(nodes, inputs, outputs, constants=(), opset=13):
    graph = b"".join(data(1, n) for n in nodes) + b"".join(data(5, c) for c in constants)
    graph += b"".join(data(11, value_info(*i)) for i in inputs) + b"".join(data(12, value_info(*o)) for o in outputs)
    return number(1, 8) + data(7, graph) + data(8, number(2, opset))


def two_outputs():
    """sum = a + b, twice = 2 * sum; `b` has a free dimension."""
    return onnx_file(
        [node("Add", ["a", "b"], ["sum"]), node("Mul", ["sum", "two"], ["twice"])],
        [("a", (2, 3)), ("b", ("batch", 3))],
        [("sum", (2, 3)), ("twice", (2, 3))],
        [floats("two", (), [2.0])],
    )


def picture_file(op="Relu", shape=(1, 3, 2, 4)):
    return onnx_file([node(op, ["image"], ["out"])], [("image", shape)], [("out", shape)])


def another_device():
    """The current device opened again: another Device object, on the same GPU."""
    current = compushady.get_current_device()
    if current.luid:
        return compushady.open_device(luid=current.luid)
    return compushady.open_device(index=[d.name for d in compushady.get_discovered_devices()].index(current.name))


def write(buffer, values):
    upload = Buffer(len(values) * 4, HEAP_UPLOAD, device=buffer.device)
    upload.upload(struct.pack("<{0}f".format(len(values)), *values))
    upload.copy_to(buffer)


def read(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK, device=buffer.device)
    buffer.copy_to(readback)
    return list(struct.unpack("<{0}f".format(buffer.size // 4), readback.readback()))


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class ModelTests(unittest.TestCase):
    def test_description(self):
        model = Model(two_outputs())
        self.assertEqual(model.inputs, [ValueInfo("a", "float", (2, 3)), ValueInfo("b", "float", ("batch", 3))])
        self.assertEqual([o.name for o in model.outputs], ["sum", "twice"])
        self.assertEqual(model.operators, [Operator("Add", 13, 1), Operator("Mul", 13, 1)])

    def test_from_a_path_and_from_any_bytes(self):
        content = two_outputs()
        for source in (bytearray(content), memoryview(content)):
            self.assertEqual(len(Model(source).inputs), 2)
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "m\u00f6del.onnx")
        try:
            with open(path, "wb") as f:
                f.write(content)
            self.assertEqual(len(Model(path).inputs), 2)
        finally:
            os.remove(path)
            os.rmdir(directory)
        self.assertRaises(OSError, Model, path)

    def test_broken_files(self):
        for source in (b"", b"not a model", two_outputs()[:-20]):
            self.assertRaises(ValueError, Model, source)

    def test_a_model_that_cannot_run_is_described(self):
        content = onnx_file([node("Gelu", ["x"], ["y"], "com.microsoft")], [("x", (1,), 7)], [("y", (1,))])
        model = Model(content)
        self.assertEqual(model.operators, [Operator("com.microsoft.Gelu", 0, 1)])
        self.assertEqual(model.inputs[0].element_type, "int64")
        with self.assertRaises(NotImplementedError) as raised:
            Session(model)
        self.assertIn("com.microsoft.Gelu", str(raised.exception))


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class SessionTests(unittest.TestCase):
    A = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    B = [10.0, 20.0, 30.0]

    def session(self):
        return Session(Model(two_outputs()), {"b": (1, 3)})

    def test_run_on_buffers(self):
        session = self.session()
        self.assertEqual(list(session.inputs), ["a", "b"])
        self.assertEqual(session.inputs["b"].shape, (1, 3))
        self.assertEqual((session.inputs["a"].buffer.size, session.inputs["a"].buffer.handle.stride), (24, 4))
        write(session.inputs["a"].buffer, self.A)
        write(session.inputs["b"].buffer, self.B)
        self.assertIsNone(session.run())
        self.assertEqual(read(session.outputs["sum"].buffer), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0])
        self.assertEqual(read(session.outputs["twice"].buffer), [22.0, 44.0, 66.0, 28.0, 50.0, 72.0])
        self.assertEqual(len(session.kernel_labels), 2)
        self.assertIn("Add_sum", session.kernel_labels[0])

    def test_record_between_copies(self):
        session = self.session()
        uploads = []
        commands = CommandList()
        for name, values in (("a", self.A), ("b", self.B)):
            upload = Buffer(len(values) * 4, HEAP_UPLOAD)
            upload.upload(struct.pack("<{0}f".format(len(values)), *values))
            commands.copy(upload, session.inputs[name].buffer)
            uploads.append(upload)
        session.record(commands)
        readback = Buffer(24, HEAP_READBACK)
        commands.copy(session.outputs["sum"].buffer, readback)
        commands.submit().wait()
        self.assertEqual(struct.unpack("<6f", readback.readback()), (11.0, 22.0, 33.0, 14.0, 25.0, 36.0))
        self.assertRaises(ValueError, session.record, commands)  # already submitted

    def test_an_output_in_a_shader(self):
        session = self.session()
        write(session.inputs["a"].buffer, self.A)
        write(session.inputs["b"].buffer, self.B)
        target = Buffer(24, stride=4)
        source = """
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(6) fn main(@builtin(global_invocation_id) id: vec3<u32>) { result[id.x] = values[id.x] + 0.5; }
"""
        after = Compute(wgsl.compile(source), srv=[session.outputs["sum"].buffer], uav=[target])
        commands = CommandList()
        session.record(commands)
        commands.dispatch(after, 1, 1, 1)
        commands.submit().wait()
        self.assertEqual(read(target), [11.5, 22.5, 33.5, 14.5, 25.5, 36.5])

    def test_shapes(self):
        model = Model(two_outputs())
        with self.assertRaises(ValueError) as raised:
            Session(model)
        self.assertIn("batch", str(raised.exception))
        for shapes in ({"b": (1, 4)}, {"b": (0, 3)}, {"b": (-1, 3)}, {"b": (1 << 64, 3)}, {"b": (1, 3), "c": (1,)}, {"b\0": (1, 3)}):
            self.assertRaises(ValueError, Session, model, shapes)

    def test_only_a_model_makes_a_session(self):
        # None first: the others were taken as the pointer to a model. The last two are native
        # objects too, of another kind.
        for wrong in (None, "model.onnx", two_outputs(), 1, self.session()._handle, compushady.get_current_device()):
            with self.assertRaises(TypeError) as raised:
                Session(wrong)
            self.assertIn("Session(Model(path))", str(raised.exception))

    def test_sizes_are_integers(self):
        model = Model(two_outputs())
        for sizes in ((1.5, 3), (1.0, 3), "13", 3):
            with self.assertRaises(TypeError) as raised:
                Session(model, {"b": sizes})
            self.assertIn("'b'", str(raised.exception))

    @unittest.skipIf(numpy is None, "numpy is not installed")
    def test_sizes_from_numpy(self):
        session = Session(Model(two_outputs()), {"b": numpy.array([1, 3], "int32")})
        self.assertEqual(session.inputs["b"].shape, (1, 3))

    def test_input_names_are_str(self):
        with self.assertRaises(TypeError) as raised:
            Session(Model(two_outputs()), {b"b": (1, 3)})
        self.assertIn("str", str(raised.exception))

    def test_too_many_dimensions(self):
        content = onnx_file([node("Relu", ["x"], ["y"])], [("x", (1,) * 33)], [("y", (1,))])
        self.assertRaises(NotImplementedError, Session, Model(content))

    def test_an_error_of_run_means_that_nothing_ran(self):
        session = self.session()
        write(session.inputs["a"].buffer, self.A)
        write(session.inputs["b"].buffer, self.B)
        self.assertIsNone(session.run())
        write(session.inputs["b"].buffer, [0.0] * 3)
        self.assertNotEqual(_lib.compushady_onnx_session_run_submit(session._handle, None), 0)
        self.assertEqual(read(session.outputs["sum"].buffer), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0])

    def test_a_session_dropped_while_it_runs(self):
        # A device of its own, for the reason that SharedFenceTests in test_shared gives.
        device = another_device()
        session = Session(Model(two_outputs()), {"b": (1, 3)}, device=device)
        write(session.inputs["a"].buffer, self.A)
        write(session.inputs["b"].buffer, self.B)
        total, handle = session.outputs["sum"].buffer, weakref.ref(session._handle)
        gate = device.create_shared_fence() if device.has_shared_fences else None
        if gate:  # the run cannot start before the session is gone
            device.queue(QueueKind.MAIN).wait_shared(gate, 1)
        try:
            fence = session.run_submit()
            del session
            self.assertIsNone(handle())
            if gate:
                self.assertFalse(fence.done)
        finally:
            if gate:
                gate.signal(1)
        fence.wait()
        self.assertEqual(read(total), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0])

    def test_a_dropped_session_is_freed_at_once(self):
        session = self.session()
        handle = weakref.ref(session._handle)
        tensor = session.outputs["sum"]
        gc.disable()
        try:
            del session
            self.assertIsNotNone(handle())  # a tensor keeps what it is part of
            del tensor
            self.assertIsNone(handle())
        finally:
            gc.enable()


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class AdoptedLifetimeTests(unittest.TestCase):
    def setUp(self):
        from test_native import unsupported_reason

        reason = unsupported_reason()
        if reason:
            self.skipTest(reason)

    def test_objects_outlive_the_adopted_device(self):
        """As the test of this name in test_native: each native object of a session, when it is
        the last to hold an adopted device, is freed before the device's owner goes."""
        backend = Backend(compushady.get_current_device().backend)
        backend.enable_debug()
        exporter = backend.get_discovered_devices()[0]
        del backend
        for kept in ("session", "buffer", "fence", "texture to tensor", "tensor to texture"):
            with self.subTest(kept=kept):
                self.keep_one(exporter, kept)

    def keep_one(self, exporter, kept):
        handles = []
        closed = []

        class Owner(object):
            def __init__(self, device):
                self.device = device

            def __del__(self):
                closed.append([h() is not None for h in handles])

        device = Device.adopt(exporter.export_native(), owner=Owner(exporter))
        session = Session(Model(picture_file()), device=device)
        texture = Texture2D(4, 2, R8G8B8A8_UNORM, device=device)
        fence = session.run_submit()
        fence.wait()
        objects = {
            "session": session._handle,
            "buffer": session.outputs["out"].buffer.handle,
            "fence": fence,
            "texture to tensor": TextureToTensor(texture, session.inputs["image"]),
            "tensor to texture": TensorToTexture(session.outputs["out"], texture),
        }
        last = objects[kept]
        handles.append(weakref.ref(last))
        del device, session, texture, fence, objects
        gc.collect()
        self.assertEqual(closed, [])
        del last
        gc.collect()
        self.assertEqual(closed, [[False]])


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
@unittest.skipIf(numpy is None, "numpy is not installed")
class NumpyTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(Model(two_outputs()), {"b": (1, 3)})

    def test_run_numpy(self):
        for start in (0, 100):
            # float64 and not contiguous: converted.
            a = numpy.arange(start, start + 12, dtype="float64").reshape(2, 6)[:, ::2]
            b = numpy.array([[0.5, 1.5, 2.5]], dtype="float16")
            outputs = self.session.run_numpy({"a": a, "b": b})
            self.assertEqual(sorted(outputs), ["sum", "twice"])
            self.assertEqual((outputs["sum"].dtype, outputs["sum"].shape), (numpy.dtype("float32"), (2, 3)))
            numpy.testing.assert_array_equal(outputs["sum"], a + b)
            numpy.testing.assert_array_equal(outputs["twice"], 2 * (a + b))

    def test_a_device_that_is_not_the_current_one(self):
        current, device = compushady.get_current_device(), another_device()
        self.assertIsNot(device, current)
        session = Session(Model(two_outputs()), {"b": (1, 3)}, device=device)
        a, b = numpy.full((2, 3), 2, "float32"), numpy.ones((1, 3), "float32")
        numpy.testing.assert_array_equal(session.run_numpy({"a": a, "b": b})["twice"], numpy.full((2, 3), 6))
        self.assertIs(compushady.get_current_device(), current)

    def test_wrong_inputs(self):
        a, b = numpy.zeros((2, 3), "float32"), numpy.zeros((1, 3), "float32")
        for inputs in ({"a": a}, {"a": a, "b": b, "c": b}, {"a": a, "b": b[0]}, {"a": a.astype("uint8"), "b": b}):
            self.assertRaises(ValueError, self.session.run_numpy, inputs)

    def test_integers(self):
        # y = table[step], next = step + step.
        file = onnx_file(
            [node("Gather", ["table", "step"], ["y"]), node("Add", ["step", "step"], ["next"])],
            [("step", (2,), 7)],
            [("y", (2,)), ("next", (2,), 7)],
            [floats("table", (3,), [1.5, 2.5, 3.5])],
        )
        model = Model(file)
        self.assertEqual((model.inputs[0].element_type, model.outputs[1].element_type), ("int64", "int64"))
        session = Session(model)
        self.assertEqual((session.inputs["step"].element_type, session.outputs["y"].element_type), ("int32", "float"))
        step = numpy.array([2, -3])
        for kind in ("int64", "int32", "int8"):
            outputs = session.run_numpy({"step": step.astype(kind)})
            numpy.testing.assert_array_equal(outputs["y"], [3.5, 1.5])
            self.assertEqual((outputs["next"].dtype, outputs["next"].tolist()), (numpy.dtype("int32"), [4, -6]))
        numpy.testing.assert_array_equal(session.run_numpy({"step": numpy.array([1, 0], "uint64")})["next"], [2, 0])
        # Every other element of four, in the type of the buffer and in one of the other byte order.
        for kind in ("int32", ">i8"):
            strided = numpy.array([2, 9, -3, 9], kind)[::2]
            self.assertEqual(session.run_numpy({"step": strided})["next"].tolist(), [4, -6])
        for wrong in (step.astype("float32"), numpy.array([1 << 31, 0]), numpy.array([0, -(1 << 31) - 1]), numpy.array([1 << 63, 0], "uint64"), step > 0):
            self.assertRaises(ValueError, session.run_numpy, {"step": wrong})
        scalar = Session(Model(onnx_file([node("Add", ["s", "s"], ["twice"])], [("s", (), 7)], [("twice", (), 7)])))
        twice = scalar.run_numpy({"s": numpy.int64(-21)})["twice"]
        self.assertEqual((twice.dtype, twice.shape, int(twice)), (numpy.dtype("int32"), (), -42))
        # A texture goes into an image of floats, not into one of integers of the same shape.
        texture, shape = Texture2D(4, 4, R8G8B8A8_UNORM), (1, 3, 2, 2)
        for element_type in (1, 7):
            image = Session(Model(onnx_file([node("Add", ["x", "x"], ["o"])], [("x", shape, element_type)], [("o", shape, element_type)])))
            if element_type == 1:
                TextureToTensor(texture, image.inputs["x"])
            else:
                self.assertRaisesRegex(ValueError, "of floats", TextureToTensor, texture, image.inputs["x"])

    def test_threads_do_not_mix_their_inputs(self):
        wrong = []

        def work(value):
            a, b = numpy.full((2, 3), value, "float32"), numpy.zeros((1, 3), "float32")
            for _ in range(20):
                if not (self.session.run_numpy({"a": a, "b": b})["sum"] == value).all():
                    wrong.append(value)

        threads = [threading.Thread(target=work, args=(value,)) for value in (1.0, 2.0, 3.0)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(wrong, [])


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class TextureTests(unittest.TestCase):
    def picture(self, width, height, texel):
        texture = Texture2D(width, height, R8G8B8A8_UNORM)
        upload = Buffer(texture.size, HEAP_UPLOAD)
        upload.upload2d(b"".join(bytes(bytearray(texel(x, y))) for y in range(height) for x in range(width)), texture.row_pitch, width, height, 4)
        upload.copy_to(texture)
        return texture

    def test_a_texture_through_a_model(self):
        texture = self.picture(4, 2, lambda x, y: (x * 51, y * 255, 102, 255))
        session = Session(Model(picture_file()))
        target = Texture2D(4, 2, R32G32B32A32_FLOAT)
        before = TextureToTensor(texture, session.inputs["image"], order="bgr", std=(1 / 255.0,) * 3)
        after = TensorToTexture(session.outputs["out"], target, order="bgr", scale=(1, 1, 1, 1), offset=(0, 0, 5, 0))
        commands = CommandList()
        before.record(commands)
        session.record(commands)
        after.record(commands)
        commands.submit().wait()
        blue, green, red = [102.0] * 8, [0.0] * 4 + [255.0] * 4, [0.0, 51.0, 102.0, 153.0] * 2
        for value, expected in zip(read(session.inputs["image"].buffer), blue + green + red):
            self.assertAlmostEqual(value, expected, delta=0.61)
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        texel = struct.unpack("<4f", readback.readback()[16:32])  # (1, 0)
        for value, expected in zip(texel, (56.0, 0.0, 102.0, 1.0)):
            self.assertAlmostEqual(value, expected, delta=0.61)

    def test_letterbox_and_the_next_texture(self):
        red, green = (self.picture(8, 2, lambda x, y, c=c: c) for c in ((255, 0, 0, 255), (0, 255, 0, 255)))
        session = Session(Model(picture_file(shape=(1, 3, 4, 4))))
        helper = TextureToTensor(red, session.inputs["image"], fit="letterbox", pad=0.5, centered=False)
        self.assertEqual(helper.placement, Placement(0, 0, 4, 1))
        self.assertEqual(helper.texture_point(4, 1), (8.0, 2.0))
        for texture, first in ((red, [1.0] * 4), (green, [0.0] * 4)):
            helper.set_texture(texture)
            commands = CommandList()
            helper.record(commands)
            commands.submit().wait()
            self.assertEqual(read(session.inputs["image"].buffer)[:16], first + [0.5] * 12)
        centred = TextureToTensor(red, session.inputs["image"], fit="letterbox")
        self.assertEqual(centred.placement, Placement(0, 1, 4, 1))

    def test_a_tensor_into_the_next_texture(self):
        session = Session(Model(picture_file()))
        first, second = (Texture2D(4, 2, R32G32B32A32_FLOAT) for _ in range(2))
        helper = TensorToTexture(session.outputs["out"], first)
        for texture, value in ((first, 1.0), (second, 2.0)):
            write(session.inputs["image"].buffer, [value] * 24)
            helper.set_texture(texture)
            commands = CommandList()
            session.record(commands)
            helper.record(commands)
            commands.submit().wait()
        for texture, value in ((first, 1.0), (second, 2.0)):
            readback = Buffer(texture.size, HEAP_READBACK)
            texture.copy_to(readback)
            self.assertEqual(struct.unpack("<4f", readback.readback()[:16]), (value, value, value, 1.0))
        self.assertRaises(ValueError, helper.set_texture, Texture2D(2, 2, R32G32B32A32_FLOAT))

    def test_video_pictures(self):
        caps = compushady.get_format_caps(NV12)
        if not caps.sampled or not caps.copy:
            self.skipTest("the device has no NV12 textures")
        # One colour, whose red is another for each matrix and range.
        y, cb, cr = 120, 90, 160
        picture = Texture2D(4, 2, NV12)
        for plane, codes in ((PLANE_Y, [y] * 8), (PLANE_UV, [cb, cr] * 2)):
            upload = Buffer(picture.plane_layout(plane=plane).size, HEAP_UPLOAD)
            upload.upload2d(bytes(bytearray(codes)), texture=picture, plane=plane)
            upload.copy_to(picture, dst_plane=plane)
        image = Session(Model(picture_file())).inputs["image"]
        for matrix, kr, kb in (("bt601", 0.299, 0.114), ("bt709", 0.2126, 0.0722), ("bt2020", 0.2627, 0.0593)):
            for full in (False, True):
                black, luma, chroma = (0, 255.0, 255.0) if full else (16, 219.0, 224.0)
                light, blue, red = (y - black) / luma, 2 * (1 - kb) * (cb - 128) / chroma, 2 * (1 - kr) * (cr - 128) / chroma
                green = -(kb * blue + kr * red) / (1 - kr - kb)
                commands = CommandList()
                TextureToTensor(picture, image, yuv_matrix=matrix, yuv_full_range=full).record(commands)
                commands.submit().wait()
                with self.subTest(matrix=matrix, full=full):
                    for value, expected in zip(read(image.buffer)[::8], (light + red, light + green, light + blue)):
                        self.assertAlmostEqual(value, expected, delta=2e-3)

    def test_wrong_arguments(self):
        texture = self.picture(4, 2, lambda x, y: (0, 0, 0, 0))
        session = Session(Model(picture_file()))
        image = session.inputs["image"]
        for wrong in ({"fit": "crop"}, {"order": "rbg"}, {"std": (0, 1, 1)}, {"mean": (0, 0)}, {"yuv_matrix": 709}, {"mean": (float("nan"), 0, 0)}):
            self.assertRaises(ValueError, TextureToTensor, texture, image, **wrong)
        self.assertRaises(ValueError, TensorToTexture, session.outputs["out"], texture, scale=(1, 1, 1))
        self.assertRaises((ValueError, NotImplementedError), TextureToTensor, image.buffer, image)
        helper = TextureToTensor(texture, image)
        self.assertRaises(ValueError, helper.set_texture, self.picture(2, 2, lambda x, y: (0, 0, 0, 0)))


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
@unittest.skipIf(numpy is None, "numpy is not installed")
@unittest.skipUnless(os.environ.get("COMPUSHADY_ONNX_MODELS"), "COMPUSHADY_ONNX_MODELS is not set")
class WholeModelTests(unittest.TestCase):
    """The models and the outputs of onnxruntime that scripts/onnx_models.py writes."""

    def test_models(self):
        directory = os.environ["COMPUSHADY_ONNX_MODELS"]
        names = sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".onnx"))
        self.assertTrue(names)
        for name in names:
            path = os.path.join(directory, name)
            with open(path + ".shape") as f:
                shape = tuple(int(d) for d in f.read().split())
            model = Model(path + ".onnx")
            image = model.inputs[0].name
            outputs = Session(model, {image: shape}).run_numpy({image: numpy.fromfile(path + ".input.f32", "<f4").reshape(shape)})
            for index, output in enumerate(outputs.values()):
                expected = numpy.fromfile("{0}.output{1}.f32".format(path, index), "<f4").reshape(output.shape)
                worst = (abs(output - expected) / numpy.maximum(abs(expected), 1)).max()
                self.assertLess(worst, 1e-2, "{0}, output {1}".format(name, index))


if __name__ == "__main__":
    unittest.main()
