"""Writes the ONNX project's conformance cases for the operators compushady::onnx supports.

    python scripts/onnx_conformance.py third_party/onnx-cases

Needs the onnx package (1.24.0 was used), whose code holds the cases. The test
(crates/compushady/tests/onnx_conformance.rs) reads the directory from COMPUSHADY_ONNX_CASES.
For each case: <name>.onnx, the values of its inputs and outputs in order as 32-bit floats in
<name>.input<i>.f32 and <name>.output<i>.f32, and <name>.shapes, a line for each output with its
position, its name and its dimensions. Prints what was written and what was left out, by
operator."""
import os
import sys

import numpy
import onnx
from onnx import numpy_helper
from onnx.backend.test.case.node import collect_testcases

OPERATORS = set("""Add AveragePool BatchNormalization Clip Concat Conv ConvTranspose Div Dropout Exp Expand
Flatten Gemm GlobalAveragePool HardSigmoid HardSwish Identity LeakyRelu MatMul MaxPool Mul Pow ReduceMean
Relu Reshape Resize Sigmoid Slice Softmax Split Sqrt Squeeze Sub Tanh Transpose Unsqueeze""".split())
# Their inputs after the first are weights or parameters: constants in every real model.
CONSTANTS_AFTER_FIRST = {"BatchNormalization", "Clip", "Conv", "ConvTranspose", "Dropout", "Gemm", "Resize"}


def floats(value):
    return isinstance(value, numpy.ndarray) and value.dtype == numpy.float32


def operator(case):
    """The operator a case is for, or None: the others, and the cases that spell an operator out
    as the nodes of its function."""
    nodes = case.model.graph.node
    if len(nodes) == 1 and nodes[0].op_type in OPERATORS and nodes[0].domain in ("", "ai.onnx"):
        return nodes[0].op_type
    return None


def write(case, directory):
    """The reason the case is left out, or None."""
    model = onnx.ModelProto()
    model.CopyFrom(case.model)
    graph = model.graph
    values, results = case.data_sets[0]
    inputs = []
    declared = list(graph.input)
    assert len(declared) == len(values), case.name
    del graph.input[:]
    for index, (info, value) in enumerate(zip(declared, values)):
        # Some are numpy's scalars; a sequence or a missing optional becomes no float32 array.
        value = numpy.asarray(value) if isinstance(value, numpy.generic) else value
        if index == 0 and not floats(value):
            return "input of %s" % getattr(value, "dtype", type(value).__name__)
        if index > 0 and (graph.node[0].op_type in CONSTANTS_AFTER_FIRST or not floats(value)):
            graph.initializer.append(numpy_helper.from_array(numpy.asarray(value), info.name))
        elif value.size == 0:
            return "an empty tensor"
        else:
            graph.input.append(info)
            inputs.append(value)
    outputs = []
    declared = list(graph.output)
    assert len(declared) == len(results), case.name
    del graph.output[:]
    for info, value in zip(declared, results):
        value = numpy.asarray(value) if isinstance(value, numpy.generic) else value
        # Dropout's mask and MaxPool's indices are not computed.
        if floats(value):
            graph.output.append(info)
            outputs.append(value)
    if not outputs:
        return "no output in float32"
    if any(value.size == 0 for value in outputs):
        return "an empty tensor"
    path = os.path.join(directory, case.name)
    onnx.save(model, path + ".onnx")
    for kind, arrays in (("input", inputs), ("output", outputs)):
        for index, value in enumerate(arrays):
            value.astype("<f4").tofile("%s.%s%d.f32" % (path, kind, index))
    with open(path + ".shapes", "w", newline="\n") as file:
        for index, (info, value) in enumerate(zip(graph.output, outputs)):
            print(index, info.name, *value.shape, file=file)
    return None


def main(directory):
    os.makedirs(directory, exist_ok=True)
    if os.listdir(directory):
        sys.exit("%s is not empty: the test would also read the cases of an older run" % directory)
    written, left, others = {}, {}, 0
    for case in collect_testcases(None):
        name = operator(case)
        if name is None:
            others += 1
            continue
        reason = write(case, directory)
        if reason is None:
            written[name] = written.get(name, 0) + 1
        else:
            left.setdefault(name, []).append("%s (%s)" % (case.name, reason))
    for name in sorted(OPERATORS):
        print("%-18s %3d written, %d left out" % (name, written.get(name, 0), len(left.get(name, []))))
        for case in left.get(name, []):
            print("    " + case)
    print("%d written, %d left out, %d for other operators or of several nodes"
          % (sum(written.values()), sum(map(len, left.values())), others))


if __name__ == "__main__":
    main(sys.argv[1])
