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

/** `attributes`: integers, floats as `{ float }`, tensors as `{ tensor }` and graphs as `{ graph }`,
 * by name. */
export function node(op, inputs, outputs, attributes = {}, domain = '') {
  const given = Object.entries(attributes).map(([name, value]) => data(5, join([data(1, name),
    ...(typeof value === 'number' ? [number(3, value)]
      : value.tensor ? [data(5, value.tensor)]
        : value.graph ? [data(6, value.graph)]
          : [[2 * 8 + 5], new Uint8Array(Float32Array.of(value.float).buffer)])])));
  return join([...inputs.map((i) => data(1, i)), ...outputs.map((o) => data(2, o)), data(3, `${op}_${outputs[0]}`), data(4, op),
    ...given, ...(domain ? [data(7, domain)] : [])]);
}

export function floats(name, shape, values) {
  return join([...shape.map((d) => number(1, d)), number(2, 1), data(8, name), data(9, new Uint8Array(Float32Array.from(values).buffer))]);
}

/** `inputs` and `outputs`: `[name, shape, elementType = 1]`. */
export function graphOf({ nodes, inputs = [], outputs, constants = [] }) {
  return join([...nodes.map((n) => data(1, n)), ...constants.map((c) => data(5, c)),
    ...inputs.map((i) => data(11, valueInfo(i))), ...outputs.map((o) => data(12, valueInfo(o)))]);
}

/** A function of the domain "own"; `inputs` and `outputs` are names. */
export function functionOf(name, inputs, outputs, nodes, opset = 13) {
  return join([data(1, name), ...inputs.map((i) => data(4, i)), ...outputs.map((o) => data(5, o)),
    ...nodes.map((n) => data(7, n)), data(9, number(2, opset)), data(10, 'own')]);
}

/** The parts of `graphOf`, an operator set and functions. */
export function onnxFile({ opset = 13, functions = [], ...graph }) {
  return join([number(1, 8), data(7, graphOf(graph)), data(8, number(2, opset)), ...functions.map((f) => data(25, f))]);
}
