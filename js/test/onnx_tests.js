// Tests of compushady/onnx, added to those of tests.js.
import * as cs from '../compushady.js';
import { Model, Session, Tensor, TensorToTexture, TextureToTensor } from '../onnx.js';
import { floats, node, onnxFile } from './onnx_file.js';

/** twice = 2 * (a + b), 10 = relu(a + b); `b` has a free dimension. The name "10" is a number, as
 * exporters write them. */
const twoOutputs = () => onnxFile({
  nodes: [node('Add', ['a', 'b'], ['sum']), node('Mul', ['sum', 'two'], ['twice']), node('Relu', ['sum'], ['10'])],
  inputs: [['a', [2, 3]], ['b', ['batch', 3]]],
  outputs: [['twice', [2, 3]], ['10', [2, 3]]],
  constants: [floats('two', [], [2])],
});
const pictureFile = (shape) => onnxFile({ nodes: [node('Relu', ['image'], ['out'])], inputs: [['image', shape]], outputs: [['out', shape]] });
const f32 = (bytes) => new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const A = Float32Array.of(1, 2, 3, 4, 5, 6);
const B = Float32Array.of(10, 20, 30);
const SHAPES = { shapes: { b: [1, 3] } };

function write(buffer, values) {
  const upload = new cs.Buffer(values.length * 4, { heap_type: cs.HEAP_UPLOAD, device: buffer.device });
  upload.upload(Float32Array.from(values));
  upload.copyTo(buffer);
}

async function read(buffer) {
  const readback = new cs.Buffer(buffer.size, { heap_type: cs.HEAP_READBACK, device: buffer.device });
  buffer.copyTo(readback);
  return f32(await readback.readback());
}

/** Rows of RGBA bytes into a new texture, which has rows of 256 bytes in a buffer. */
function picture(width, height, texels) {
  const texture = new cs.Texture2D(width, height, cs.R8G8B8A8_UNORM);
  const upload = new cs.Buffer(texture.size, cs.HEAP_UPLOAD);
  upload.upload2d(Uint8Array.from(texels.flat()), texture.rowPitch, width, height, 4);
  upload.copyTo(texture);
  return texture;
}

async function texels(texture) {
  const readback = new cs.Buffer(texture.size, cs.HEAP_READBACK);
  texture.copyTo(readback);
  return readback.readback2d(texture.rowPitch, texture.width, texture.height, 4);
}

export function addTests({ test, STORAGE, assert, assertEqual, assertRejects }) {
  const same = (a, b, what) => assert(JSON.stringify(a) === JSON.stringify(b), `${what}: ${JSON.stringify(a)} instead of ${JSON.stringify(b)}`);
  const close = (a, b, tolerance = 1e-6) => assert(a.length === b.length && b.every((v, i) => Math.abs(a[i] - v) <= tolerance), `expected ${b}, got ${a}`);

  test('onnx: a model described', async () => {
    const file = twoOutputs();
    for (const source of [file, file.buffer, new DataView(file.buffer)]) {
      const model = new Model(source);
      same(model.inputs, [{ name: 'a', elementType: 'float', shape: [2, 3] }, { name: 'b', elementType: 'float', shape: ['batch', 3] }], 'inputs');
      same(model.outputs.map((o) => o.name), ['twice', '10'], 'outputs');
      same(model.operators, [{ name: 'Add', opset: 13, count: 1 }, { name: 'Mul', opset: 13, count: 1 }, { name: 'Relu', opset: 13, count: 1 }], 'operators');
      model.free();
    }
  });

  test('onnx: wrong files and arguments', async () => {
    for (const source of [new Uint8Array(0), new TextEncoder().encode('not a model'), twoOutputs().slice(0, -20)]) {
      await assertRejects(() => new Model(source));
    }
    for (const source of ['model.onnx', undefined, [1, 2]]) await assertRejects(() => new Model(source), /bytes/);
    await assertRejects(() => new Session(twoOutputs()), /takes a Model/);
  });

  test('onnx: a model that cannot run is described', STORAGE, async () => {
    const model = new Model(onnxFile({ nodes: [node('NoSuchThing', ['x'], ['y'])], inputs: [['x', [2]]], outputs: [['y', [2]]] }));
    same(model.operators.map((o) => o.name), ['NoSuchThing'], 'operators');
    await assertRejects(() => new Session(model), /NoSuchThing/);
  });

  test('onnx: no session on WebGL2', async () => {
    if (!cs.getCurrentDevice().compute) await assertRejects(() => new Session(new Model(twoOutputs()), SHAPES), /webgl2: it has no compute/);
  });

  test('onnx: shapes', STORAGE, async () => {
    const model = new Model(twoOutputs());
    await assertRejects(() => new Session(model), /batch/);
    await assertRejects(() => new Session(model, { shapes: { b: [1, 3], c: [1] } }), /c/);
    for (const size of [-1, 1.5, NaN, 2 ** 32]) await assertRejects(() => new Session(model, { shapes: { b: [size, 3] } }), /integer/);
  });

  test('onnx: a session on buffers', STORAGE, async () => {
    const session = new Session(new Model(twoOutputs()), SHAPES);
    same([...session.outputs.keys()], ['twice', '10'], 'order of the outputs');
    const b = session.inputs.get('b');
    assert(b instanceof Tensor && b.buffer instanceof cs.Buffer && b.name === 'b', 'a Tensor');
    same(b.shape, [1, 3], 'shape');
    assert(session.kernelLabels.length >= 2, 'labels');
    write(session.inputs.get('a').buffer, A);
    write(b.buffer, B);
    const fence = session.run();
    assert(fence instanceof cs.Fence, 'a Fence');
    await fence;
    assert(fence.done, 'done');
    close(await read(session.outputs.get('twice').buffer), [22, 44, 66, 28, 50, 72]);
    close(await read(session.outputs.get('10').buffer), [11, 22, 33, 14, 25, 36]);
  });

  test('onnx: recorded between copies', STORAGE, async () => {
    const session = new Session(new Model(twoOutputs()), SHAPES);
    const upload = new cs.Buffer(36, cs.HEAP_UPLOAD);
    upload.upload(Float32Array.of(...A, ...B));
    const readback = new cs.Buffer(24, cs.HEAP_READBACK);
    const list = new cs.CommandList();
    list.copy(upload, session.inputs.get('a').buffer, { size: 24 });
    list.copy(upload, session.inputs.get('b').buffer, { size: 12, src_offset: 24 });
    session.record(list);
    list.copy(session.outputs.get('twice').buffer, readback);
    await list.submit();
    close(f32(await readback.readback()), [22, 44, 66, 28, 50, 72]);
    await assertRejects(() => session.record(list), /already submitted/);
  });

  test('onnx: runArrays', STORAGE, async () => {
    const session = new Session(new Model(twoOutputs()), SHAPES);
    // Calls that overlap keep their inputs apart, also when the caller changes the array.
    const a = Float32Array.from(A);
    const first = session.runArrays({ b: B, a });
    a.fill(0);
    const second = session.runArrays({ a, b: B });
    close((await first).twice, [22, 44, 66, 28, 50, 72]);
    const outputs = await second;
    same(Object.keys(outputs).sort(), ['10', 'twice'], 'outputs');
    close(outputs['10'], [10, 20, 30, 10, 20, 30]);
    await assertRejects(() => session.runArrays({ a: A }), /inputs are a, b/);
    await assertRejects(() => session.runArrays({ a: A, c: B }), /inputs are a, b/);
    await assertRejects(() => session.runArrays({ a: A, b: [1, 2, 3] }), /Float32Array/);
    await assertRejects(() => session.runArrays({ a: A, b: A }), /3 values, not 6/);
  });

  test('onnx: another device', STORAGE, async () => {
    const device = await cs.requestDevice();
    const session = new Session(new Model(twoOutputs()), { ...SHAPES, device });
    assert(session.device === device && session.inputs.get('a').buffer.device === device, 'device');
    close((await session.runArrays({ a: A, b: B })).twice, [22, 44, 66, 28, 50, 72]);
    same(device.debugMessages(), [], 'validation');
  });

  test('onnx: free', STORAGE, async () => {
    const model = new Model(twoOutputs());
    const session = new Session(model, SHAPES);
    model.free();
    write(session.inputs.get('a').buffer, A);
    write(session.inputs.get('b').buffer, B);
    const fence = session.run();
    session.free();
    await fence;
    close(await read(session.outputs.get('twice').buffer), [22, 44, 66, 28, 50, 72]);
    await assertRejects(() => session.run());
  });

  test('onnx: a texture through a model', STORAGE, async () => {
    const session = new Session(new Model(pictureFile([1, 3, 2, 2])));
    const source = picture(2, 2, [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [51, 102, 153, 255]]);
    const target = new cs.Texture2D(2, 2, cs.R8G8B8A8_UNORM);
    // Channels swapped on the way in and again on the way out; mean and scale undo each other.
    const before = new TextureToTensor(source, session.inputs.get('image'), { order: 'bgr', mean: [-1, -1, -1], std: [0.5, 0.5, 0.5] });
    const after = new TensorToTexture(session.outputs.get('out'), target, { order: 'bgr', scale: [0.5, 0.5, 0.5, 1], offset: [-1, -1, -1, 0] });
    const pass = async () => {
      const list = new cs.CommandList();
      before.record(list);
      session.record(list);
      after.record(list);
      await list.submit();
    };
    await pass();
    close(await read(session.inputs.get('image').buffer), [2, 2, 4, 3.2, 2, 4, 2, 2.8, 4, 2, 2, 2.4], 1e-4);
    assertEqual(await texels(target), await texels(source), 'texels');
    const next = picture(2, 2, [[1, 2, 3, 255], [4, 5, 6, 255], [7, 8, 9, 255], [10, 11, 12, 255]]);
    const other = new cs.Texture2D(2, 2, cs.R8G8B8A8_UNORM);
    before.setTexture(next);
    after.setTexture(other);
    await pass();
    assertEqual(await texels(other), await texels(next), 'texels of the next texture');
  });

  test('onnx: letterbox', STORAGE, async () => {
    const session = new Session(new Model(pictureFile([1, 3, 4, 4])));
    const input = session.inputs.get('image');
    const before = new TextureToTensor(picture(2, 1, [[255, 255, 255, 255], [255, 255, 255, 255]]), input, { fit: 'letterbox', pad: 0.5 });
    same(before.placement, { x: 0, y: 1, width: 4, height: 2 }, 'placement');
    same(before.texturePoint(2, 2), [1, 0.5], 'texturePoint');
    const list = new cs.CommandList();
    before.record(list);
    await list.submit();
    close((await read(input.buffer)).slice(0, 16), [0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1, 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5]);
    const top = new TextureToTensor(picture(2, 1, [[0, 0, 0, 0], [0, 0, 0, 0]]), input, { fit: 'letterbox', centered: false });
    same(top.placement, { x: 0, y: 0, width: 4, height: 2 }, 'placement at the top');
  });

  test('onnx: wrong arguments of the texture passes', STORAGE, async () => {
    const session = new Session(new Model(pictureFile([1, 3, 2, 2])));
    const [input, output] = [session.inputs.get('image'), session.outputs.get('out')];
    const texture = picture(2, 2, [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
    await assertRejects(() => new TextureToTensor(texture, input, { fit: 'crop' }), /stretch, letterbox/);
    await assertRejects(() => new TextureToTensor(texture, input, { order: 'rgba' }), /rgb, bgr/);
    await assertRejects(() => new TextureToTensor(texture, input, { std: [1, 1] }), /3 values, not 2/);
    await assertRejects(() => new TensorToTexture(output, texture, { scale: [1] }), /4 values, not 1/);
    await assertRejects(() => new TextureToTensor(input.buffer, input), /buffer/);
    await assertRejects(() => new TensorToTexture(output, new cs.Texture2D(3, 2, cs.R8G8B8A8_UNORM)), /2x2/);
  });
}
