"""ONNX vision models on the GPU, on compute shaders: ``Model`` and ``Session``.

Part of compushady's native library (the ``onnx`` feature of ``compushady-capi``, on by default).
The operators it runs are listed in the documentation of the Rust module ``compushady::onnx``.
Shapes are fixed when a session is made, and tensors are 32-bit floats or 32-bit integers.

    model = Model("yolo11n.onnx")
    session = Session(model)  # shapes={"images": (1, 3, 640, 640)} when the file leaves them open
    outputs = session.run_numpy({"images": array})
    boxes = outputs["output0"]

Or with everything on the GPU, a texture in and the output's buffer to the next pass:

    before = TextureToTensor(camera, session.inputs["images"], fit="letterbox", pad=114 / 255)
    commands = CommandList()
    before.record(commands)
    session.record(commands)
    commands.submit().wait()
    session.outputs["output0"].buffer  # a Buffer of floats
"""
import collections
import ctypes
import os
import threading
from operator import index as _index

from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, _device_or_current, _numpy
from compushady._native import Fence, Resource, _check, _command_list_arg, _create, _cstr, _Handle, _lib, _out, _resource_arg, _sig, _u32, _u64, _usize, _vp

if not hasattr(_lib, "compushady_onnx_model_load"):
    raise ImportError("this compushady library was built without ONNX models (the onnx feature of compushady-capi)")

__all__ = ["Model", "Session", "Tensor", "TextureToTensor", "TensorToTexture", "ValueInfo", "Operator", "Placement"]

_INPUT, _OUTPUT = 0, 1
_FITS = {"stretch": 0, "letterbox": 1}
_ORDERS = {"rgb": 0, "bgr": 1}
_YUV_MATRICES = {"bt601": 0, "bt709": 1, "bt2020": 2}

_f32 = ctypes.c_float


class _Dim(ctypes.Structure):
    _fields_ = [("size", _u64), ("name", _cstr)]


class _ValueInfo(ctypes.Structure):
    _fields_ = [("name", _cstr), ("element_type", _cstr), ("dims", ctypes.POINTER(_Dim)), ("rank", _u32), ("has_shape", _u32)]


class _Operator(ctypes.Structure):
    _fields_ = [("name", _cstr), ("opset", ctypes.c_int64), ("count", _u64)]


class _Shape(ctypes.Structure):
    _fields_ = [("input", _cstr), ("sizes", ctypes.POINTER(_u64)), ("rank", _u32)]


class _Tensor(ctypes.Structure):
    _fields_ = [("name", _cstr), ("sizes", ctypes.POINTER(_u64)), ("rank", _u32), ("element_type", _cstr)]


class _TextureToTensorDesc(ctypes.Structure):
    _fields_ = [
        ("fit", _u32),
        ("pad", _f32),
        ("centered", _u32),
        ("order", _u32),
        ("mean", _f32 * 3),
        ("std", _f32 * 3),
        ("yuv_matrix", _u32),
        ("yuv_full_range", _u32),
    ]


class _TensorToTextureDesc(ctypes.Structure):
    _fields_ = [("order", _u32), ("scale", _f32 * 4), ("offset", _f32 * 4)]


class _Placement(ctypes.Structure):
    _fields_ = [("x", _u32), ("y", _u32), ("width", _u32), ("height", _u32)]


_pusize = ctypes.POINTER(_usize)
_pf32 = ctypes.POINTER(_f32)

_sig("compushady_onnx_model_load", [_cstr, _usize, _out])
_sig("compushady_onnx_model_free", [_vp], None)
_sig("compushady_onnx_model_values", [_vp, _u32, ctypes.POINTER(ctypes.POINTER(_ValueInfo)), _pusize])
_sig("compushady_onnx_model_operators", [_vp, ctypes.POINTER(ctypes.POINTER(_Operator)), _pusize])
_sig("compushady_onnx_session_create", [_vp, _vp, ctypes.POINTER(_Shape), _u32, _out])
_sig("compushady_onnx_session_free", [_vp], None)
_sig("compushady_onnx_session_tensors", [_vp, _u32, ctypes.POINTER(ctypes.POINTER(_Tensor)), _pusize])
_sig("compushady_onnx_session_buffer", [_vp, _u32, _u32, _out])
_sig("compushady_onnx_session_kernel_labels", [_vp, ctypes.POINTER(ctypes.POINTER(_cstr)), _pusize])
_sig("compushady_onnx_session_record", [_vp, _vp])
_sig("compushady_onnx_session_run", [_vp])
_sig("compushady_onnx_session_run_submit", [_vp, _out])
_sig("compushady_onnx_texture_to_tensor_create", [_vp, _vp, _u32, _u32, ctypes.POINTER(_TextureToTensorDesc), _out])
_sig("compushady_onnx_texture_to_tensor_free", [_vp], None)
_sig("compushady_onnx_texture_to_tensor_set_texture", [_vp, _vp])
_sig("compushady_onnx_texture_to_tensor_placement", [_vp, ctypes.POINTER(_Placement)])
_sig("compushady_onnx_texture_to_tensor_texture_point", [_vp, _f32, _f32, _pf32, _pf32])
_sig("compushady_onnx_texture_to_tensor_record", [_vp, _vp])
_sig("compushady_onnx_tensor_to_texture_create", [_vp, _u32, _u32, _vp, ctypes.POINTER(_TensorToTextureDesc), _out])
_sig("compushady_onnx_tensor_to_texture_free", [_vp], None)
_sig("compushady_onnx_tensor_to_texture_set_texture", [_vp, _vp])
_sig("compushady_onnx_tensor_to_texture_record", [_vp, _vp])

ValueInfo = collections.namedtuple("ValueInfo", "name element_type shape")
ValueInfo.__doc__ = """What the file says of an input or an output. ``element_type`` is ONNX's name of it
("float", "int64"). ``shape`` is a tuple of ints, with a str (its name in the file, or "?") for a
dimension the model leaves open, or None when the file gives no shape."""
Operator = collections.namedtuple("Operator", "name opset count")
Operator.__doc__ = """An operator a model uses: its name, the version of its operator set (0 when the file
does not give it) and how many nodes are this operator."""
Placement = collections.namedtuple("Placement", "x y width height")
Placement.__doc__ = "Where the picture is in the input, in the input's pixels."


def _array(call, item, *args):
    """The array a call gives as a pointer and a count. It lives as long as the object asked."""
    items, count = ctypes.POINTER(item)(), _usize()
    _check(call(*(args + (ctypes.byref(items), ctypes.byref(count)))))
    return [items[i] for i in range(count.value)]


def _text(data):
    return data.decode("utf8", "replace")


def _choice(choices, value, what):
    try:
        return choices[value]
    except (KeyError, TypeError):
        raise ValueError("{0} is one of {1}, not {2!r}".format(what, ", ".join(sorted(choices)), value)) from None


def _floats(values, count, what):
    values = tuple(values)
    if len(values) != count:
        raise ValueError("{0} has {1} values, not {2}".format(what, count, len(values)))
    return (_f32 * count)(*values)


class Model(_Handle):
    """A parsed ``.onnx`` file: ``source`` is its path, or its contents as bytes. It belongs to
    no device. A model that ``Session`` refuses can still be described."""

    _free = _lib.compushady_onnx_model_free

    def __init__(self, source):
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        else:
            with open(os.fspath(source), "rb") as f:
                data = f.read()
        _Handle.__init__(self, _create(_lib.compushady_onnx_model_load, data, len(data)))

    def _values(self, kind):
        values = []
        for info in _array(_lib.compushady_onnx_model_values, _ValueInfo, self, kind):
            dims = [info.dims[i] for i in range(info.rank)]
            shape = tuple(int(d.size) if d.name is None else _text(d.name) for d in dims)
            values.append(ValueInfo(_text(info.name), _text(info.element_type), shape if info.has_shape else None))
        return values

    @property
    def inputs(self):
        """A list of ``ValueInfo``, in the file's order: what the caller fills, not the weights."""
        return self._values(_INPUT)

    @property
    def outputs(self):
        """A list of ``ValueInfo``, in the file's order."""
        return self._values(_OUTPUT)

    @property
    def operators(self):
        """A list of ``Operator``, sorted by name, whether they are supported or not."""
        return [Operator(_text(o.name), int(o.opset), int(o.count)) for o in _array(_lib.compushady_onnx_model_operators, _Operator, self)]


class Tensor(object):
    """An input or an output of a ``Session``: ``buffer`` (a ``Buffer`` in the default heap, in ONNX
    order), ``shape`` (a tuple of ints) and ``element_type``, what the buffer holds: "float", or
    "int32" also where the model has int64. An output that only reshapes an
    input, or another output, has the same memory as it."""

    def __init__(self, session, kind, index, name, shape, element_type):
        self.name = name
        self.shape = shape
        self.element_type = element_type
        # What the helpers below pass to the library. Not the session itself: a session and its
        # tensors that held each other would keep their memory until the garbage collector ran.
        self._at = (session._handle, kind, index)
        buffer = Buffer.__new__(Buffer)
        buffer.device = session.device
        buffer.heap = None
        buffer.shared = False
        buffer.handle = Resource(_create(_lib.compushady_onnx_session_buffer, session._handle, kind, index))
        buffer.handle._device = session.device
        self.buffer = buffer

    def __repr__(self):
        return "<Tensor {0!r} {1} {2}>".format(self.name, self.element_type, self.shape)


class _SessionHandle(_Handle):
    _free = _lib.compushady_onnx_session_free


class Session(object):
    """``model`` compiled for ``device`` (None: the current one). ``shapes`` gives the inputs whose
    dimensions the model leaves open a shape: ``{"images": (1, 3, 640, 640)}``.

    ``inputs`` and ``outputs`` are ordered dicts of ``Tensor`` by name. Raises
    NotImplementedError for a model that cannot run, naming every operator that is missing, and
    ValueError for a broken file or a wrong shape.

    ``run_numpy`` may be called from several threads, one runs at a time, but ``run()``,
    ``run_submit()`` and a submitted ``record()`` use the same buffers without waiting for it or
    for each other, so two runs of one session must not overlap."""

    def __init__(self, model, shapes=None, device=None):
        if not isinstance(model, Model):
            # The library takes a pointer: ctypes would pass a str, bytes or an int as one.
            raise TypeError("model is a Model, not {0}: Session(Model(path))".format(type(model).__name__))
        self.device = _device_or_current(device)
        shapes = dict(shapes or {})
        native = (_Shape * len(shapes))()
        for item, (name, sizes) in zip(native, shapes.items()):
            if not isinstance(name, str):
                raise TypeError("input names are str, not {0}".format(type(name).__name__))
            try:
                sizes = [_index(size) for size in sizes]
            except TypeError:
                raise TypeError("the shape of {0!r} is of integers, not {1!r}".format(name, sizes)) from None
            if any(size < 0 or size >> 64 for size in sizes):
                raise ValueError("the shape of {0!r} is {1}".format(name, sizes))
            data = name.encode("utf8")
            if b"\0" in data:
                raise ValueError("ONNX model has no input {0!r}".format(name))
            item.input, item.sizes, item.rank = data, (_u64 * len(sizes))(*sizes), len(sizes)
        self._handle = _SessionHandle(_create(_lib.compushady_onnx_session_create, self.device, model, native, len(shapes)))
        # As _keeps_device does for compushady's own: a handle is freed before its device.
        self._handle._device = self.device
        self.inputs = self._tensors(_INPUT)
        self.outputs = self._tensors(_OUTPUT)
        self._lock = threading.Lock()
        self._staging = None

    def _tensors(self, kind):
        tensors = collections.OrderedDict()
        for index, info in enumerate(_array(_lib.compushady_onnx_session_tensors, _Tensor, self._handle, kind)):
            name = _text(info.name)
            shape = tuple(int(info.sizes[i]) for i in range(info.rank))
            tensors[name] = Tensor(self, kind, index, name, shape, _text(info.element_type))
        return tensors

    @property
    def kernel_labels(self):
        """One label for each dispatch, in order: the operator and the node's name."""
        return [_text(label) for label in _array(_lib.compushady_onnx_session_kernel_labels, _cstr, self._handle)]

    def record(self, command_list):
        """Append the model's dispatches to ``command_list``, between the caller's own passes."""
        _check(_lib.compushady_onnx_session_record(self._handle, _command_list_arg(command_list.handle)))

    def run(self):
        """Run the model on what the input buffers hold, and wait for it."""
        _check(_lib.compushady_onnx_session_run(self._handle))

    def run_submit(self):
        """``run`` without waiting. Returns a ``Fence`` (``wait()``, ``done``, ``await``): the
        outputs are complete when it is."""
        fence = Fence(_create(_lib.compushady_onnx_session_run_submit, self._handle))
        fence._device = self._handle._device
        return fence

    def run_numpy(self, inputs):
        """Run the model on numpy arrays, one for each input by name, and return a dict of new
        arrays, of float32 or int32. Every input must be there, in its exact shape. One of floats
        takes floats of any size: integers are refused, as a model wants its pixels scaled first.
        One of integers takes integers of any size that fit in 32 bits. It copies through an
        upload and a readback buffer for each tensor, made at the first call and kept."""
        numpy = _numpy()
        if set(inputs) != set(self.inputs):
            raise ValueError("the inputs are {0}, not {1}".format(sorted(self.inputs), sorted(inputs)))
        arrays = []
        for name, tensor in self.inputs.items():
            array = numpy.asarray(inputs[name])
            integers = tensor.element_type == "int32"
            if array.dtype.kind not in ("iu" if integers else "f"):
                raise ValueError("the input {0!r} takes {1}, not {2}".format(name, "integers" if integers else "floats", array.dtype))
            if array.shape != tensor.shape:
                raise ValueError("the input {0!r} is {1}, not {2}".format(name, tensor.shape, array.shape))
            if integers and array.size and (array.min() < -(1 << 31) or array.max() >= 1 << 31):
                raise ValueError("the input {0!r} has integers of more than 32 bits".format(name))
            # Not ascontiguousarray, which makes a scalar a list of one.
            arrays.append(numpy.array(array, dtype=numpy.int32 if integers else numpy.float32, order="C"))
        with self._lock:
            if self._staging is None:
                self._staging = [
                    [(tensor, Buffer(tensor.buffer.size, heap_type, device=self.device)) for tensor in tensors.values()]
                    for heap_type, tensors in ((HEAP_UPLOAD, self.inputs), (HEAP_READBACK, self.outputs))
                ]
            uploads, readbacks = self._staging
            commands = CommandList(device=self.device)
            for (tensor, staging), array in zip(uploads, arrays):
                staging.upload(array)
                commands.copy(staging, tensor.buffer)
            self.record(commands)
            for tensor, staging in readbacks:
                commands.copy(tensor.buffer, staging)
            commands.submit().wait()
            return {tensor.name: staging.readback_numpy("int32" if tensor.element_type == "int32" else "float32", tensor.shape) for tensor, staging in readbacks}


class TextureToTensor(_Handle):
    """Writes ``texture`` into ``tensor``, an input ``[1, 3, H, W]`` or ``[3, H, W]`` of a session:
    resized, normalised, channels in ``order`` ("rgb" or "bgr"). It reads the formats of colours
    and the NV12 and P010 pictures of a video decoder.

    ``fit`` is "stretch", or "letterbox": as large as the proportions allow, the rest filled with
    ``pad`` (a value as the texture gives it: YOLO models take 114 / 255), in the middle when
    ``centered`` and at the top left otherwise. The input gets ``(value - mean) / std`` with the
    values of the texture, 0 to 1 for the UNORM formats: a model that wants 0 to 255 has a ``std``
    of 1 / 255. ``yuv_matrix`` ("bt601", "bt709", "bt2020") and ``yuv_full_range`` are for NV12
    and P010."""

    _free = _lib.compushady_onnx_texture_to_tensor_free

    def __init__(
        self,
        texture,
        tensor,
        fit="stretch",
        pad=0.0,
        centered=True,
        order="rgb",
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        yuv_matrix="bt709",
        yuv_full_range=False,
    ):
        desc = _TextureToTensorDesc(
            _choice(_FITS, fit, "fit"),
            pad,
            1 if centered else 0,
            _choice(_ORDERS, order, "order"),
            _floats(mean, 3, "mean"),
            _floats(std, 3, "std"),
            _choice(_YUV_MATRICES, yuv_matrix, "yuv_matrix"),
            1 if yuv_full_range else 0,
        )
        session, kind, index = tensor._at
        create = _lib.compushady_onnx_texture_to_tensor_create
        _Handle.__init__(self, _create(create, _resource_arg(texture.handle), session, kind, index, ctypes.byref(desc)))
        self._device = session._device

    def set_texture(self, texture):
        """Read another texture of the same size and format from now on (a video's next frame)."""
        _check(_lib.compushady_onnx_texture_to_tensor_set_texture(self, _resource_arg(texture.handle)))

    @property
    def placement(self):
        """The ``Placement`` of the picture in the input: all of it unless letterboxed."""
        p = _Placement()
        _check(_lib.compushady_onnx_texture_to_tensor_placement(self, ctypes.byref(p)))
        return Placement(p.x, p.y, p.width, p.height)

    def texture_point(self, x, y):
        """The point of the texture, in its pixels, that is at (``x``, ``y``) of the input: puts a
        detector's boxes back on the picture."""
        tx, ty = _f32(), _f32()
        _check(_lib.compushady_onnx_texture_to_tensor_texture_point(self, x, y, ctypes.byref(tx), ctypes.byref(ty)))
        return tx.value, ty.value

    def record(self, command_list):
        """Append the pass to ``command_list``, before ``Session.record``."""
        _check(_lib.compushady_onnx_texture_to_tensor_record(self, _command_list_arg(command_list.handle)))


class TensorToTexture(_Handle):
    """Writes ``tensor``, an output ``[1, C, H, W]`` or ``[C, H, W]`` of 1, 3 or 4 channels, into
    ``texture``, of the same size: ``value * scale + offset``, both in the order of the tensor's
    channels, which is ``order`` ("rgb" or "bgr")."""

    _free = _lib.compushady_onnx_tensor_to_texture_free

    def __init__(self, tensor, texture, order="rgb", scale=(1.0, 1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0, 0.0)):
        desc = _TensorToTextureDesc(_choice(_ORDERS, order, "order"), _floats(scale, 4, "scale"), _floats(offset, 4, "offset"))
        session, kind, index = tensor._at
        create = _lib.compushady_onnx_tensor_to_texture_create
        _Handle.__init__(self, _create(create, session, kind, index, _resource_arg(texture.handle), ctypes.byref(desc)))
        self._device = session._device

    def set_texture(self, texture):
        """Write another texture of the same size and format from now on."""
        _check(_lib.compushady_onnx_tensor_to_texture_set_texture(self, _resource_arg(texture.handle)))

    def record(self, command_list):
        """Append the pass to ``command_list``, after ``Session.record``."""
        _check(_lib.compushady_onnx_tensor_to_texture_record(self, _command_list_arg(command_list.handle)))
