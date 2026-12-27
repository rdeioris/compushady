"""Writes the ONNX project's own test suite, unmodified, for tests/onnx_suite.rs.

    python scripts/onnx_suite.py DIRECTORY

Each case is two files: NAME.onnx, the model as the suite has it, and NAME.case, its inputs and the
outputs it expects. manifest.txt has the number of cases, then their names. Needs the onnx package
(the numbers in the test are those of onnx 1.24.0).

A .case file, all little endian:

    "ONNXCASE"  f64 relative tolerance  f64 absolute tolerance
    u32 number of inputs,  then each: name, value
    u32 number of outputs, then each: name, value

    name:   u32 length, UTF-8
    value:  u8 kind: 0 nothing (an empty optional), 1 a tensor, 2 a sequence
    tensor: i32 TensorProto.DataType, u32 rank, u64 each dimension, then the elements:
            u64 length and that many bytes, one byte or more for each element (those of 2 and 4 bits
            have a byte each); of strings, each u32 length and UTF-8
    sequence: u32 length, then the values
"""
import glob
import os
import struct
import sys
import warnings

import numpy
import onnx
from onnx import helper, numpy_helper
from onnx.backend.test.case.node import collect_testcases
from onnx.backend.test.loader import load_model_tests


def text(value):
    data = value if isinstance(value, bytes) else str(value).encode("utf-8")
    return struct.pack("<I", len(data)) + data


def tensor(array):
    if array.dtype.kind in "OSU":
        kind, data = onnx.TensorProto.STRING, b"".join(text(v) for v in array.reshape(-1))
    else:
        kind = helper.np_dtype_to_tensor_dtype(array.dtype)
        data = array.astype(array.dtype.newbyteorder("<")).tobytes()
        data = struct.pack("<Q", len(data)) + data
    return struct.pack("<BiI", 1, kind, array.ndim) + struct.pack("<%dQ" % array.ndim, *array.shape) + data


def value(given):
    if given is None:
        return struct.pack("<B", 0)
    if isinstance(given, onnx.TensorProto):
        given = numpy_helper.to_array(given)
    if isinstance(given, onnx.SequenceProto):
        given = numpy_helper.to_list(given)
    if isinstance(given, onnx.OptionalProto):
        given = numpy_helper.to_optional(given)
        return value(given)
    if isinstance(given, (list, tuple)):
        return struct.pack("<BI", 2, len(given)) + b"".join(map(value, given))
    return tensor(numpy.asarray(given))


def write(directory, name, model, inputs, outputs, rtol, atol):
    graph = model.graph
    # Old files list the initializers among the inputs.
    held = {t.name for t in graph.initializer}
    named = [i.name for i in graph.input if i.name not in held or len(graph.input) == len(inputs)]
    assert len(named) >= len(inputs), name
    assert len(graph.output) == len(outputs), name
    data = b"ONNXCASE" + struct.pack("<dd", rtol, atol)
    for names, values in ((named, inputs), ([o.name for o in graph.output], outputs)):
        data += struct.pack("<I", len(values))
        data += b"".join(text(n) + value(v) for n, v in zip(names, values))
    with open(os.path.join(directory, name + ".onnx"), "wb") as file:
        file.write(model.SerializeToString())
    with open(os.path.join(directory, name + ".case"), "wb") as file:
        file.write(data)


def stored(path, info):
    """The value of a .pb file of a test_data_set, of the type the graph says."""
    with open(path, "rb") as file:
        data = file.read()
    kind = info.type.WhichOneof("value")
    proto = {"sequence_type": onnx.SequenceProto, "optional_type": onnx.OptionalProto}.get(kind, onnx.TensorProto)()
    proto.ParseFromString(data)
    return proto


def main(directory):
    os.makedirs(directory, exist_ok=True)
    if os.listdir(directory):
        sys.exit("%s is not empty: the test would also read the cases of an older run" % directory)
    names = []
    for case in collect_testcases(None):
        (inputs, outputs), = case.data_sets
        write(directory, case.name, case.model, inputs, outputs, case.rtol, case.atol)
        names.append(case.name)
    for case in load_model_tests(kind="simple"):
        model = onnx.load(os.path.join(case.model_dir, "model.onnx"))
        sets = sorted(glob.glob(os.path.join(case.model_dir, "test_data_set_*")))
        for index, folder in enumerate(sets):
            values = [[stored(os.path.join(folder, "%s_%d.pb" % (kind, i)), info)
                       for i, info in enumerate(infos)
                       if os.path.exists(os.path.join(folder, "%s_%d.pb" % (kind, i)))]
                      for kind, infos in (("input", model.graph.input), ("output", model.graph.output))]
            name = case.name + ("" if len(sets) == 1 else "_set%d" % index)
            write(directory, name, model, values[0], values[1], case.rtol, case.atol)
            names.append(name)
    assert len(set(names)) == len(names)
    # Last: without it, or with another number of files, the test takes the set for a partial one.
    with open(os.path.join(directory, "manifest.txt"), "w", newline="\n") as file:
        print(len(names), *sorted(names), sep="\n", file=file)
    print("onnx %s: %d cases written" % (onnx.__version__, len(names)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    warnings.filterwarnings("ignore")
    main(sys.argv[1])
