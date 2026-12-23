// Writes small ONNX files for the tests: protobuf fields by number, as test/test_onnx.py does.
const text = new TextEncoder();
const join = (parts) => Uint8Array.from(parts.flatMap((p) => Array.from(p)));

function varint(value) {
  const out = [];
  for (; value >= 128; value = Math.floor(value / 128)) out.push((value % 128) | 128);
  return [...out, value];
}

const number = (field, value) => [...varint(field * 8), ...varint(value)];
const data = (field, value) => {
  const bytes = typeof value === 'string' ? text.encode(value) : value;
  return [...varint(field * 8 + 2), ...varint(bytes.length), ...bytes];
};

/** A string in `shape` is a dimension the model leaves open. */
function valueInfo([name, shape, elementType = 1]) {
  const dims = join(shape.map((d) => data(1, typeof d === 'string' ? data(2, d) : number(1, d))));
  return join([data(1, name), data(2, data(1, join([number(1, elementType), data(2, dims)])))]);
}

export function node(op, inputs, outputs) {
  return join([...inputs.map((i) => data(1, i)), ...outputs.map((o) => data(2, o)), data(3, `${op}_${outputs[0]}`), data(4, op)]);
}

export function floats(name, shape, values) {
  return join([...shape.map((d) => number(1, d)), number(2, 1), data(8, name), data(9, new Uint8Array(Float32Array.from(values).buffer))]);
}

/** `inputs` and `outputs`: `[name, shape, elementType = 1]`. */
export function onnxFile({ nodes, inputs, outputs, constants = [], opset = 13 }) {
  const graph = join([...nodes.map((n) => data(1, n)), ...constants.map((c) => data(5, c)),
    ...inputs.map((i) => data(11, valueInfo(i))), ...outputs.map((o) => data(12, valueInfo(o)))]);
  return join([number(1, 8), data(7, graph), data(8, number(2, opset))]);
}
