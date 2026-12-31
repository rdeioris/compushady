"""Writes the small models of ../run.gd into this folder. Needs the packages onnx and numpy."""
import os
import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper, save

HERE = os.path.dirname(os.path.abspath(__file__))


def write(name, nodes, inputs, outputs, weights=()):
    value = lambda v: h.make_tensor_value_info(*v)
    graph = h.make_graph(nodes, name, [value(v) for v in inputs], [value(v) for v in outputs],
                         [numpy_helper.from_array(a, n) for n, a in weights])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    checker.check_model(model, full_check=True)
    save(model, os.path.join(HERE, name + ".onnx"))


one, two = np.float32(1), np.float32(2)

# y = 2x + 1, of any number of rows; n + n.
write("rows",
      [h.make_node("Mul", ["x", "two"], ["d"]), h.make_node("Add", ["d", "one"], ["y"]),
       h.make_node("Add", ["n", "n"], ["twice"])],
      [("x", T.FLOAT, ["rows", 4]), ("n", T.INT64, [3])],
      [("y", T.FLOAT, ["rows", 4]), ("twice", T.INT64, [3])],
      [("one", one), ("two", two)])

# A picture, inverted.
write("invert",
      [h.make_node("Sub", ["one", "image"], ["inverted"])],
      [("image", T.FLOAT, [1, 3, 24, 32])], [("inverted", T.FLOAT, [1, 3, 24, 32])], [("one", one)])

# Many dispatches: twelve turns of a rotation by 30 degrees with a Tanh between, which a session
# does not make one of.
angle = np.pi / 6
turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]], np.float32)
nodes, last = [], "x"
for i in range(12):
    nodes += [h.make_node("MatMul", [last, "turn"], [f"m{i}"]), h.make_node("Tanh", [f"m{i}"], [f"t{i}"])]
    last = f"t{i}"
nodes[-1].output[0] = "y"
write("turns", nodes, [("x", T.FLOAT, [5, 2])], [("y", T.FLOAT, [5, 2])], [("turn", turn)])

# The shape of its output depends on the values: not for the GPU.
write("nonzero", [h.make_node("NonZero", ["x"], ["where"])],
      [("x", T.FLOAT, [6])], [("where", T.INT64, [1, "count"])])
