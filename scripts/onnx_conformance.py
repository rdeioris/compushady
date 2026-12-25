"""Writes the ONNX project's conformance cases for the operators compushady::onnx supports.

    python scripts/onnx_conformance.py third_party/onnx-cases

Needs the onnx package (1.24.0 was used), whose code holds the cases. The test
(crates/compushady/tests/onnx_conformance.rs) reads the directory from COMPUSHADY_ONNX_CASES.
Takes every case whose nodes are all supported operators, also those that spell a function out
as several nodes. For each: <name>.onnx, the values of its inputs and outputs in order as 32-bit
floats in <name>.input<i>.f32 and <name>.output<i>.f32, or, of int32 and int64, as 32-bit integers
in files that end in .i32, and <name>.shapes, a line for each output
with its position, its name and its dimensions. The last file is manifest.txt: the number of
cases, then their names. Prints what was written and what was left out, by operator."""
import collections
import os
import re
import sys

import numpy
import onnx
from onnx import numpy_helper
from onnx.backend.test.case.node import collect_testcases

GRAPH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../crates/compushady/src/onnx/graph.rs")
# The first input we give as a constant, with all after it: weights, bounds, shapes, scales. In a
# model some can be computed (those of Gemm and Clip, say), which the module refuses.
CONSTANTS_FROM = {"BatchNormalization": 1, "Clip": 1, "Conv": 1, "ConvTranspose": 1, "CenterCropPad": 1, "Dropout": 1, "Gemm": 1,
                  "Pad": 1, "Resize": 1, "Range": 0, "ConstantOfShape": 0, "Equal": 0, "Expand": 1,
                  "ReduceL2": 1, "ReduceMax": 1, "ReduceMean": 1, "Reshape": 1, "Slice": 1, "Split": 1,
                  "Squeeze": 1, "Unsqueeze": 1}


def supported():
    """The operators the module takes, from its own list."""
    with open(GRAPH, encoding="utf-8") as file:
        listed = re.search(r"const SUPPORTED: &\[&str\] = &\[(.*?)\];", file.read(), re.S)
    return set(re.findall(r'"(\w+)"', listed.group(1)))


def floats(value):
    return isinstance(value, numpy.ndarray) and value.dtype == numpy.float32


def integers(value):
    """Those that a tensor of a session holds in its 32 bits."""
    if not isinstance(value, numpy.ndarray) or value.dtype not in (numpy.int32, numpy.int64):
        return False
    return value.size == 0 or (value.min() >= -(1 << 31) and value.max() < 1 << 31)


def array(value):
    """Some values are numpy's scalars, and those of the casts TensorProtos."""
    if isinstance(value, onnx.TensorProto):
        value = numpy_helper.to_array(value)
    return numpy.asarray(value) if isinstance(value, numpy.generic) else value


def write(case, operator, directory, operators, moved):
    """The reason the case is left out, or None. Counts in `moved` what the case has and the
    file does not."""
    model = onnx.ModelProto()
    model.CopyFrom(case.model)
    graph = model.graph
    missing = {("" if node.domain in ("", "ai.onnx") else node.domain + ".") + node.op_type
               for node in graph.node} - operators
    if missing:
        return "needs " + ", ".join(sorted(missing))
    values, results = case.data_sets[0]
    parameters = {name for node in graph.node
                  for name in list(node.input)[CONSTANTS_FROM.get(node.op_type, len(node.input)):]}
    # Of an operator that is spelled out: the case has its inputs, the nodes have others too.
    parameters |= {info.name for info in list(graph.input)[CONSTANTS_FROM.get(operator, len(graph.input)):]}
    # Only a constant one may be of integers.
    exponents = {node.input[1] for node in graph.node if node.op_type == "Pow"}
    inputs = []
    constants = 0
    declared = list(graph.input)
    assert len(declared) == len(values), case.name
    del graph.input[:]
    for index, (info, value) in enumerate(zip(declared, values)):
        value = array(value)
        kept = floats(value) or (integers(value) and info.name not in exponents)
        # Booleans in any place: the first input of a Where is its condition.
        if info.name in parameters or (isinstance(value, numpy.ndarray) and not kept
                                         and (index > 0 or value.dtype == bool)):
            graph.initializer.append(numpy_helper.from_array(value, info.name))
            constants += 1
            continue
        if not kept:
            return "input of %s" % getattr(value, "dtype", type(value).__name__)
        elif value.size == 0:
            return "an empty tensor"
        else:
            graph.input.append(info)
            inputs.append(value)
    if not inputs:
        return "every input is a constant"
    outputs = []
    declared = list(graph.output)
    assert len(declared) == len(results), case.name
    del graph.output[:]
    for info, value in zip(declared, map(array, results)):
        # Dropout's mask and MaxPool's indices are not computed.
        if floats(value) or (integers(value) and graph.node[0].op_type != "MaxPool"):
            graph.output.append(info)
            outputs.append(value)
    if not outputs:
        return "no output of floats or integers"
    if any(value.size == 0 for value in outputs):
        return "an empty tensor"
    moved["inputs"] += constants
    moved["outputs"] += len(declared) - len(outputs)
    path = os.path.join(directory, case.name)
    onnx.save(model, path + ".onnx")
    for kind, arrays in (("input", inputs), ("output", outputs)):
        for index, value in enumerate(arrays):
            kind_of, suffix = ("<f4", "f32") if floats(value) else ("<i4", "i32")
            value.astype(kind_of).tofile("%s.%s%d.%s" % (path, kind, index, suffix))
    with open(path + ".shapes", "w", newline="\n") as file:
        for index, (info, value) in enumerate(zip(graph.output, outputs)):
            print(index, info.name, *value.shape, file=file)
    return None


def main(directory):
    os.makedirs(directory, exist_ok=True)
    if os.listdir(directory):
        sys.exit("%s is not empty: the test would also read the cases of an older run" % directory)
    operators = supported()
    cases = collect_testcases(None)
    whole = {case.name: case.model.graph.node[0].op_type for case in cases if "_expanded" not in case.name}
    names = []
    written, total = collections.Counter(), collections.Counter()
    moved = collections.defaultdict(collections.Counter)
    left = collections.defaultdict(lambda: collections.defaultdict(list))
    for case in cases:
        base, expanded, _ = case.name.partition("_expanded")
        name = whole.get(base, "?") + (" as its function" if expanded else "")
        total[name] += 1
        reason = write(case, whole.get(base), directory, operators, moved[name])
        if reason is None:
            written[name] += 1
            names.append(case.name)
        else:
            left[name][reason].append(case.name)
    # Of these every case is left out, for the operator itself (of ONNX's domains, any).
    others = [name for name in sorted(total) if name not in operators and not written[name]
              and all(re.fullmatch(r"needs ([a-z.]+\.)?" + re.escape(name), reason) for reason in left[name])]
    print("Not supported: " + ", ".join("%s (%d)" % (name, total[name]) for name in others))
    for name in sorted((set(total) | operators) - set(others)):
        print("%s: %d of %d written, %d inputs made constants, %d outputs dropped"
              % (name, written[name], total[name], moved[name]["inputs"], moved[name]["outputs"]))
        for reason, cases in sorted(left[name].items()):
            shown = len(cases) if name.split()[0] in operators else 0
            print("    %d left out, %s%s" % (len(cases), reason, "".join("\n        " + c for c in cases[:shown])))
    # Last: without it, or with another number of files, the test takes the set for a partial one.
    with open(os.path.join(directory, "manifest.txt"), "w", newline="\n") as file:
        print(len(names), *sorted(names), sep="\n", file=file)
    print("%d of %d cases written, %d inputs made constants, %d outputs dropped"
          % (len(names), sum(total.values()), sum(m["inputs"] for m in moved.values()),
             sum(m["outputs"] for m in moved.values())))


if __name__ == "__main__":
    main(sys.argv[1])
