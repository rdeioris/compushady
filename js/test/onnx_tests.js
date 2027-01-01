// Tests of compushady/onnx, added to those of tests.js.
import * as cs from '../compushady.js';
import { Model, Session, Tensor, TensorToTexture, TextureToTensor } from '../onnx.js';
// Runners have no JavaScript wrapper yet.
import * as native from '../dist/compushady_wasm.js';
import { floats, functionOf, graphOf, node, onnxFile } from './onnx_file.js';

/** twice = 2 * (a + b), 10 = relu(a + b); `b` has a free dimension. The name "10" is a number, as
 * exporters write them. */
const twoOutputs = () => onnxFile({
  nodes: [node('Add', ['a', 'b'], ['sum']), node('Mul', ['sum', 'two'], ['twice']), node('Relu', ['sum'], ['10'])],
  inputs: [['a', [2, 3]], ['b', ['batch', 3]]],
  outputs: [['twice', [2, 3]], ['10', [2, 3]]],
  constants: [floats('two', [], [2])],
});
/** y = relu(a + w), with weights in buffers of their own. */
const weighted = () => onnxFile({
  nodes: [node('Add', ['a', 'w'], ['sum']), node('Relu', ['sum'], ['y'])],
  inputs: [['a', [2, 3]]],
  outputs: [['y', [2, 3]]],
  constants: [floats('w', [2, 3], [1, 1, 1, 1, 1, 1])],
});
const pictureFile = (shape) => onnxFile({ nodes: [node('Relu', ['image'], ['out'])], inputs: [['image', shape]], outputs: [['out', shape]] });
const f32 = (bytes) => new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
/** y = relu(a + w) in the shape that the input `to` says: the last node fails for a wrong one. */
const reshaped = () => onnxFile({
  nodes: [node('Add', ['a', 'w'], ['sum']), node('Relu', ['sum'], ['r']), node('Reshape', ['r', 'to'], ['y'])],
  inputs: [['a', ['n', 3]], ['to', ['rank'], 7]],
  outputs: [['y', ['p', 'q']]],
  constants: [floats('w', [1, 3], [1, 1, 1])],
});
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

/** A runner on the current device, which gets all the work it can do. */
function runnerOf(file) {
  const model = new native.OnnxModel(file);
  try {
    return native.OnnxRunner.onDevice(model, cs.getCurrentDevice().handle, 0);
  } finally {
    model.free();
  }
}

/** Resolves to the values of the first output. `inputs`: `[name, type, shape, array]`. */
async function runOne(runner, inputs) {
  const given = new native.OnnxValues();
  for (const [name, type, shape, array] of inputs) given.add(name, type, Float64Array.from(shape), new Uint8Array(array.buffer.slice(0)));
  const [[, , , bytes]] = (await runner.run(given)).all();
  return f32(bytes);
}

/** `reshaped` with rows of 3 of this value, into the shape `to`. */
const runReshaped = (runner, rows, value, to) => runOne(runner, [
  ['a', 1, [rows, 3], new Float32Array(rows * 3).fill(value)], ['to', 7, [to.length], BigInt64Array.from(to, BigInt)]]);
const placesOf = (runner) => runner.report().map(([, , place]) => place);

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

export function addTests({ test, STORAGE, assert, assertEqual, assertRejects, countBuffers }) {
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
    // The bytes of a view, which starts and ends inside its buffer.
    const padded = new Uint8Array(file.length + 13).fill(0xff);
    padded.set(file, 5);
    same(new Model(padded.subarray(5, 5 + file.length)).inputs.map((i) => i.name), ['a', 'b'], 'inputs of a subarray');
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
    await assertRejects(() => new Session(model), /batch.*\{ shapes \}` in JavaScript/);
    same(new Session(model, { shapes: new Map([['b', [1, 3]]]) }).inputs.get('b').shape, [1, 3], 'shape from a Map');
    await assertRejects(() => new Session(model, { shapes: new Map([['c', [1]]]) }), /c/);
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
    const fence = session.runSubmit();
    assert(fence instanceof cs.Fence, 'a Fence');
    await fence;
    assert(fence.done, 'done');
    close(await read(session.outputs.get('twice').buffer), [22, 44, 66, 28, 50, 72]);
    close(await read(session.outputs.get('10').buffer), [11, 22, 33, 14, 25, 36]);
    write(b.buffer, [0, 0, 0]);
    assert(session.run() === undefined, 'run returns nothing');
    close(await read(session.outputs.get('10').buffer), A);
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
    const part = Float32Array.of(-1, ...A, -1).subarray(1, 7);
    close((await session.runArrays({ a: part, b: B })).twice, [22, 44, 66, 28, 50, 72]);
    await assertRejects(() => session.runArrays({ a: A }), /inputs are a, b/);
    await assertRejects(() => session.runArrays({ a: A, c: B }), /inputs are a, b/);
    await assertRejects(() => session.runArrays({ a: A, b: [1, 2, 3] }), /Float32Array/);
    await assertRejects(() => session.runArrays({ a: A, b: A }), /3 values, not 6/);
  });

  test('onnx: integers', STORAGE, async () => {
    // y = table[step], next = step + step.
    const session = new Session(new Model(onnxFile({
      nodes: [node('Gather', ['table', 'step'], ['y']), node('Add', ['step', 'step'], ['next'])],
      inputs: [['step', [2], 7]],
      outputs: [['y', [2]], ['next', [2], 7]],
      constants: [floats('table', [3], [1.5, 2.5, 3.5])],
    })));
    same([...session.inputs.values(), ...session.outputs.values()].map((t) => t.elementType), ['int32', 'float', 'int32'], 'types');
    const { y, next } = await session.runArrays({ step: Int32Array.of(2, -3) });
    assert(y instanceof Float32Array && next instanceof Int32Array, 'the types of the outputs');
    close(y, [3.5, 1.5]);
    same([...next], [4, -6], 'next');
    await assertRejects(() => session.runArrays({ step: Float32Array.of(2, 1) }), /step takes an Int32Array/);
    const texture = new cs.Texture2D(4, 4, cs.R8G8B8A8_UNORM);
    await assertRejects(() => new TextureToTensor(texture, session.inputs.get('step')), /floats/);
    await assertRejects(() => new TensorToTexture(session.outputs.get('next'), texture), /floats/);
  });

  test('onnx: a batch', STORAGE, async () => {
    // y = the first channel + 10 times the second, mean = that of each channel.
    const session = new Session(new Model(onnxFile({
      nodes: [node('Conv', ['x', 'w'], ['y']), node('GlobalAveragePool', ['x'], ['mean'])],
      inputs: [['x', ['n', 2, 1, 3]]],
      outputs: [['y', ['n', 1, 1, 3]], ['mean', ['n', 2, 1, 1]]],
      constants: [floats('w', [1, 2, 1, 1], [1, 10])],
    })), { shapes: { x: [2, 2, 1, 3] } });
    const { y, mean } = await session.runArrays({ x: Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3) });
    close(y, [41, 52, 63, 17, 28, 39]);
    close(mean, [2, 5, 8, 2]);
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
    const fence = session.runSubmit();
    session.free();
    await fence;
    close(await read(session.outputs.get('twice').buffer), [22, 44, 66, 28, 50, 72]);
    session.free();
    model.free();
    for (const use of [() => session.run(), () => session.runSubmit(), () => session.record(new cs.CommandList()), () => session.kernelLabels]) {
      await assertRejects(use, /^the session was freed$/);
    }
    for (const use of [() => model.inputs, () => model.outputs, () => model.operators, () => new Session(model, SHAPES)]) {
      await assertRejects(use, /^the model was freed$/);
    }
    let error = null;
    await session.runArrays({ a: A, b: B }).catch((e) => { error = e; });
    assert(error?.message === 'the session was freed', `runArrays: ${error}`);
  });

  test('onnx: texture passes of a freed session', STORAGE, async () => {
    const session = new Session(new Model(pictureFile([1, 3, 1, 1])));
    const [input, output] = [session.inputs.get('image'), session.outputs.get('out')];
    const source = picture(1, 1, [[51, 102, 153, 255]]);
    const before = new TextureToTensor(source, input);
    const after = new TensorToTexture(output, new cs.Texture2D(1, 1, cs.R8G8B8A8_UNORM));
    session.free();
    const list = new cs.CommandList();
    before.record(list);
    after.record(list);
    await list.submit();
    close(await read(input.buffer), [0.2, 0.4, 0.6], 1e-4);
    await assertRejects(() => new TextureToTensor(source, input), /^the session was freed$/);
    await assertRejects(() => new TensorToTexture(output, source), /^the session was freed$/);
  });

  test('onnx: free gives the memory back', STORAGE, () => countBuffers(async (live) => {
    const model = new Model(weighted());
    // What is left of a freed session: the buffers of its inputs and outputs, until they go too.
    const left = (session, what) => {
      const tensors = [...session.inputs.values(), ...session.outputs.values()];
      assert(live() === tensors.length, `${what}: ${live()} buffers instead of ${tensors.length}`);
      for (const { buffer } of tensors) buffer.handle.free();
      assert(live() === 0, `${what}: ${live()} buffers without the tensors`);
    };
    let session = new Session(model);
    session.run();
    await cs.getCurrentDevice().waitIdle();
    session.free();
    left(session, 'after a run');
    session = new Session(model);
    const fence = session.runSubmit();
    session.free();
    assert(live() > 2, 'the run needs its buffers');
    await cs.getCurrentDevice().waitIdle();
    left(session, 'after a run not awaited');
    assert(fence.done, 'done');
    session = new Session(model);
    await session.runArrays({ a: A });
    session.free();
    left(session, 'after runArrays');
    // The uploads of the weights end without a run.
    session = new Session(model);
    session.free();
    await cs.getCurrentDevice().waitIdle();
    left(session, 'without a run');
  }));

  test('onnx: runArrays frees its buffers', STORAGE, () => countBuffers(async (live) => {
    const session = new Session(new Model(twoOutputs()), SHAPES);
    const run = () => session.runArrays({ a: A, b: B });
    await run();
    const once = live();
    for (let i = 0; i < 4; i++) await run();
    assert(live() === once, `${live()} buffers after 5 runs, ${once} after 1`);
    await Promise.all([run(), run(), run()]);
    assert(live() === once, `${live()} buffers after 3 runs at once, ${once} after 1`);
    // An error before the submit: the copies already recorded keep nothing.
    session.record = () => { throw new Error('not recorded'); };
    await assertRejects(run, /not recorded/);
    assert(live() === once, `${live()} buffers after an error, ${once} before`);
  }));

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
    const unset = new TextureToTensor(picture(2, 1, [[0, 0, 0, 0], [0, 0, 0, 0]]), input, { fit: 'letterbox', pad: null });
    same(unset.placement, { x: 0, y: 1, width: 4, height: 2 }, 'placement with a null pad');
  });

  test('onnx: wrong arguments of the texture passes', STORAGE, async () => {
    const session = new Session(new Model(pictureFile([1, 3, 2, 2])));
    const [input, output] = [session.inputs.get('image'), session.outputs.get('out')];
    const texture = picture(2, 2, [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
    await assertRejects(() => new TextureToTensor(texture, input, { fit: 'crop' }), /stretch, letterbox/);
    await assertRejects(() => new TextureToTensor(texture, input, { order: 'rgba' }), /rgb, bgr/);
    for (const pad of ['0.5', NaN, Infinity, [0.5]]) {
      await assertRejects(() => new TextureToTensor(texture, input, { fit: 'letterbox', pad }), /pad is a finite number/);
    }
    await assertRejects(() => new TextureToTensor(texture, input, { std: [1, 1] }), /3 values, not 2/);
    await assertRejects(() => new TensorToTexture(output, texture, { scale: [1] }), /4 values, not 1/);
    await assertRejects(() => new TextureToTensor(input.buffer, input), /buffer/);
    await assertRejects(() => new TensorToTexture(output, new cs.Texture2D(3, 2, cs.R8G8B8A8_UNORM)), /2x2/);
  });

  test('onnx: a runner without compute shaders', async () => {
    if (cs.getCurrentDevice().compute) return;
    const runner = runnerOf(weighted());
    close(await runOne(runner, [['a', 1, [2, 3], A]]), [2, 3, 4, 5, 6, 7]);
    for (const [operator, , place, why] of runner.report()) assert(place === 'cpu' && /no compute shaders/.test(why), `${operator}: ${place}, ${why}`);
  });

  test('onnx: an attention with masks', async () => {
    // Infinities and the lowest float in the mask, a query that sees nothing, and the fourth output,
    // of which mode 2 is the scores with the mask.
    const LOW = -3.4028234663852886e38;
    const mask = Float32Array.of(-Infinity, -Infinity, -Infinity, LOW, -Infinity, LOW, 0.5, 0, -Infinity);
    const some = (count) => Float32Array.from({ length: count }, (_, i) => ((i * i * 7 + i * 3) % 23) / 4 - 2);
    for (const mode of [0, 1, 2, 3]) {
      for (const causal of [0, 1]) {
        const what = `mode ${mode}, causal ${causal}`;
        const model = new native.OnnxModel(onnxFile({
          nodes: [node('Attention', ['q', 'k', 'v', 'm'], ['y', '', '', 's'], { is_causal: causal, qk_matmul_output_mode: mode, softcap: { float: 2 } })],
          inputs: [['q', [1, 2, 3, 4]], ['k', [1, 2, 3, 4]], ['v', [1, 2, 3, 5]], ['m', [3, 3]]],
          outputs: [['y', [1, 2, 3, 5]], ['s', [1, 2, 3, 3]]],
          opset: 23,
        }));
        const inputs = [['q', [1, 2, 3, 4], some(24)], ['k', [1, 2, 3, 4], some(24)], ['v', [1, 2, 3, 5], some(30)], ['m', [3, 3], mask]];
        const both = async (runner) => {
          const given = new native.OnnxValues();
          for (const [name, shape, array] of inputs) given.add(name, 1, Float64Array.from(shape), new Uint8Array(array.buffer.slice(0)));
          return (await runner.run(given)).all().map(([, , , bytes]) => f32(bytes));
        };
        const expected = await both(new native.OnnxRunner(model));
        close(expected[0].slice(0, 5), [0, 0, 0, 0, 0]);
        const runner = native.OnnxRunner.onDevice(model, cs.getCurrentDevice().handle, 0);
        // The second time with what the first has compiled.
        for (let run = 0; run < 2; run++) {
          (await both(runner)).forEach((made, output) => {
            const at = expected[output].findIndex((e, i) => !(made[i] === e || Math.abs(made[i] - e) <= 1e-5));
            assert(at < 0, `${what}, output ${output}: ${made[at]} at ${at}, not ${expected[output][at]}`);
          });
        }
        const [[, , place, why]] = runner.report();
        const wanted = cs.getCurrentDevice().compute ? /its masks are made on the CPU/ : /no compute shaders/;
        assert(place === 'cpu' && wanted.test(why), `${what}: ${place}, ${why}`);
      }
    }
  });

  test('onnx: functions 64 deep', async () => {
    // Each has an If, whose one branch calls the next.
    const nested = (levels) => onnxFile({
      nodes: [node('F0', ['yes', 'x'], ['y'], {}, 'own')],
      inputs: [['x', ['n']], ['yes', [], 9]],
      outputs: [['y', ['n']]],
      functions: Array.from({ length: levels }, (_, at) => {
        const last = at + 1 === levels;
        const then = last ? node('Exp', ['v'], ['t']) : node(`F${at + 1}`, ['yes', 'v'], ['t'], {}, 'own');
        const branches = {
          then_branch: { graph: graphOf({ nodes: [then], outputs: [['t', ['n']]] }) },
          else_branch: { graph: graphOf({ nodes: [node('Neg', ['v'], ['e'])], outputs: [['e', ['n']]] }) },
        };
        return functionOf(`F${at}`, ['yes', 'v'], ['w'], [node('If', ['yes'], ['w'], branches)]);
      }),
    });
    const runner = runnerOf(nested(64));
    for (const [yes, wanted] of [[1, Math.E], [0, -1], [1, Math.E]]) {
      close(await runOne(runner, [['x', 1, [2], Float32Array.of(1, 1)], ['yes', 9, [], Uint8Array.of(yes)]]), [wanted, wanted], 1e-5);
    }
    await assertRejects(() => runnerOf(nested(65)), /64 deep/);
  });

  test('onnx: a loop', async () => {
    // As `recurrence` in onnx_loops.rs: each pass multiplies the state by `m` and adds what is around,
    // and gives the sum of each row too.
    const [passes, size] = [40, 16];
    const square = [size, size];
    const body = graphOf({
      nodes: [
        node('Identity', ['on'], ['still']),
        node('MatMul', ['s', 'm'], ['sm']),
        node('Add', ['sm', 'twice'], ['next']),
        node('ReduceSum', ['next', 'axis'], ['sum'], { keepdims: 0 }),
      ],
      inputs: [['i', [], 7], ['on', [], 9], ['s', square]],
      outputs: [['still', [], 9], ['next', square], ['sum', [size]]],
    });
    const file = onnxFile({
      nodes: [node('Add', ['x', 'x'], ['twice']), node('Loop', ['n', '', 'x'], ['last', 'sums'], { body: { graph: body } })],
      inputs: [['x', square], ['m', square], ['n', [], 7], ['axis', [1], 7]],
      outputs: [['last', square], ['sums', ['passes', size]]],
      opset: 21,
    });
    const x = Float32Array.from({ length: size * size }, (_, i) => (i % 7) / 7);
    const m = Float32Array.from(x, (_, i) => (i % (size + 1) ? 0.1 / size : 0.5));
    let last = Array.from(x);
    const sums = [];
    for (let pass = 0; pass < passes; pass++) {
      last = last.map((_, at) => {
        const [row, column] = [at - (at % size), at % size];
        let sum = 2 * x[at];
        for (let k = 0; k < size; k++) sum += last[row + k] * m[k * size + column];
        return sum;
      });
      for (let row = 0; row < size; row++) sums.push(last.slice(row * size, (row + 1) * size).reduce((a, b) => a + b));
    }
    const run = async (runner) => {
      const given = new native.OnnxValues();
      for (const [name, type, shape, array] of [['x', 1, square, x], ['m', 1, square, m], ['n', 7, [], BigInt64Array.of(BigInt(passes))], ['axis', 7, [1], BigInt64Array.of(1n)]]) {
        given.add(name, type, Float64Array.from(shape), new Uint8Array(array.buffer.slice(0)));
      }
      const made = (await runner.run(given)).all();
      same(made.map(([name, type, shape]) => [name, type, [...shape]]), [['last', 'float', square], ['sums', 'float', [passes, size]]], 'outputs');
      close(f32(made[0][3]), last, 1e-4);
      close(f32(made[1][3]), sums, 1e-3);
    };
    const model = new native.OnnxModel(file);
    await run(new native.OnnxRunner(model));
    const device = cs.getCurrentDevice();
    const runner = native.OnnxRunner.onDevice(model, device.handle, 0);
    const { createComputePipeline } = globalThis.GPUDevice?.prototype ?? {};
    let compiled = 0;
    if (device.compute) {
      GPUDevice.prototype.createComputePipeline = function (desc) {
        compiled++;
        return createComputePipeline.call(this, desc);
      };
    }
    try {
      await run(runner);
      assert(compiled > 0 === device.compute, `${compiled} pipelines in the first run`);
      // What it has compiled serves the passes of the others.
      compiled = 0;
      for (let round = 0; round < 3; round++) await run(runner);
      assert(compiled === 0, `${compiled} pipelines after the first run`);
    } finally {
      if (device.compute) GPUDevice.prototype.createComputePipeline = createComputePipeline;
    }
    const places = Object.fromEntries(runner.report().map(([operator, , place]) => [operator, place]));
    same([places.Loop, places.MatMul], ['cpu', device.compute ? 'gpu' : 'cpu'], 'places');
  });

  test('onnx: functions that copy too much', async () => {
    // Each call copies a tensor of 1 MiB: 200 fit in the 256 MiB there are in a browser, 300 do not.
    const elements = 1 << 18;
    const value = { tensor: floats('', [elements], new Float32Array(elements).fill(1)) };
    const calls = (count) => onnxFile({
      nodes: [...Array.from({ length: count }, (_, at) => node('F', [], [`c${at}`], {}, 'own')), node('Add', ['x', `c${count - 1}`], ['y'])],
      inputs: [['x', [1]]],
      outputs: [['y', [elements]]],
      functions: [functionOf('F', [], ['w'], [node('Constant', [], ['w'], { value })])],
    });
    await assertRejects(() => runnerOf(calls(300)), /too many bytes, more than 268435456/);
    const made = await runOne(runnerOf(calls(200)), [['x', 1, [1], Float32Array.of(1)]]);
    assert(made.length === elements && made.every((v) => v === 2), 'other values');
  });

  test('onnx: runs of one runner at once', STORAGE, async () => {
    const runner = runnerOf(reshaped());
    for (let round = 0; round < 3; round++) {
      const runs = [[2, 1], [2, 5], [4, 7], [2, 9]];
      const made = await Promise.all(runs.map(([rows, value]) => runReshaped(runner, rows, value, [3, rows])));
      runs.forEach(([rows, value], index) => close(made[index], Array(rows * 3).fill(value + 1)));
      assert(placesOf(runner).includes('gpu'), `round ${round}: on the ${placesOf(runner)}`);
    }
  });

  test('onnx: an error of a run', STORAGE, async () => {
    const runner = runnerOf(reshaped());
    const good = async (value) => close(await runReshaped(runner, 2, value, [3, 2]), Array(6).fill(value + 1));
    const bad = () => assertRejects(() => runReshaped(runner, 2, 1, [4, 2]), /Reshape/);
    await bad();
    await good(1);
    await Promise.all([good(2), bad(), good(3)]);
    await assertRejects(() => runOne(runner, [['b', 1, [2, 3], A]]), /no input "b"/);
    await good(4);

    // One of two runs cannot read what the GPU made.
    const { mapAsync } = GPUBuffer.prototype;
    GPUBuffer.prototype.mapAsync = function () {
      GPUBuffer.prototype.mapAsync = mapAsync;
      return Promise.reject(new Error('not mapped'));
    };
    try {
      const ends = await Promise.allSettled([good(5), good(6)]);
      same(ends.map((end) => end.status).sort(), ['fulfilled', 'rejected'], 'one error');
      assert(/not mapped/.test(ends.find((end) => end.reason).reason), 'its reason');
    } finally {
      GPUBuffer.prototype.mapAsync = mapAsync;
    }
    await Promise.all([good(7), good(8)]);
    assert(placesOf(runner).includes('gpu'), `on the ${placesOf(runner)}`);
  });

  test('onnx: what only the browser finds is an error of the run', STORAGE, async () => {
    const runner = runnerOf(weighted());
    const run = () => runOne(runner, [['a', 1, [2, 3], A]]);
    // As without memory: the buffer is made, and is not valid.
    const { createBuffer } = GPUDevice.prototype;
    GPUDevice.prototype.createBuffer = function (desc) {
      return createBuffer.call(this, desc.usage & GPUBufferUsage.STORAGE ? { ...desc, usage: 0 } : desc);
    };
    let ends;
    try {
      ends = await Promise.allSettled([run(), run()]);
    } finally {
      GPUDevice.prototype.createBuffer = createBuffer;
    }
    same(ends.map((end) => end.status), ['rejected', 'rejected'], 'both are wrong');
    close(await run(), [2, 3, 4, 5, 6, 7]);
    same(placesOf(runner), ['gpu', 'gpu'], 'places');
  });

  test('onnx: weights without memory are not kept', STORAGE, async () => {
    // The first write is that of the weights. Without it they stay zero, as when the buffer they are
    // uploaded through gets no memory, and what runs later is valid.
    const withoutIt = async (run, onError) => {
      const { createBuffer } = GPUDevice.prototype;
      const { writeBuffer } = GPUQueue.prototype;
      let device;
      GPUDevice.prototype.createBuffer = function (desc) {
        if (!device) this.addEventListener('uncapturederror', onError);
        device = this;
        return createBuffer.call(this, desc);
      };
      GPUQueue.prototype.writeBuffer = function (buffer, offset, ...data) {
        GPUQueue.prototype.writeBuffer = writeBuffer;
        return writeBuffer.call(this, buffer, buffer.size, ...data);
      };
      try {
        await assertRejects(run);
      } finally {
        GPUDevice.prototype.createBuffer = createBuffer;
        GPUQueue.prototype.writeBuffer = writeBuffer;
        device?.removeEventListener('uncapturederror', onError);
      }
    };
    // Someone else takes the errors as they come.
    let taken = 0;
    const runner = runnerOf(weighted());
    const run = () => runOne(runner, [['a', 1, [2, 3], A]]);
    await withoutIt(run, () => { taken += cs.getCurrentDevice().debugMessages().length; });
    assert(taken > 0, 'no error was taken');
    close(await run(), [2, 3, 4, 5, 6, 7]);
    // The run ends on the CPU, before the errors come: its last node reads nothing of the GPU.
    const both = runnerOf(onnxFile({
      nodes: [node('Add', ['a', 'w'], ['sum']), node('Relu', ['sum'], ['r']), node('Reshape', ['b', 'to'], ['y'])],
      inputs: [['a', [2, 3]], ['b', [2]], ['to', ['rank'], 7]],
      outputs: [['r', [2, 3]], ['y', ['n']]],
      constants: [floats('w', [2, 3], [1, 1, 1, 1, 1, 1])],
    }));
    const runBoth = (to) => runOne(both, [['a', 1, [2, 3], A], ['b', 1, [2], Float32Array.of(1, 2)], ['to', 7, [1], BigInt64Array.of(to)]]);
    await withoutIt(() => runBoth(5n), () => {});
    close(await runBoth(2n), [2, 3, 4, 5, 6, 7]);
  });

  test('onnx: a runner frees its buffers', STORAGE, () => countBuffers(async (live) => {
    // Nothing is submitted while it waits, which would free them too.
    const settles = async (count, what) => {
      for (let tries = 0; tries < 100 && live() !== count; tries++) await new Promise((done) => { setTimeout(done, 20); });
      assert(live() === count, `${what}: ${live()} buffers instead of ${count}`);
    };
    const model = new Model(weighted());
    const session = new Session(model);
    await cs.getCurrentDevice().waitIdle();
    // And those that the input is written through and the output read through.
    const kept = live() + 2;
    session.free();
    for (const { buffer } of [...session.inputs.values(), ...session.outputs.values()]) buffer.handle.free();
    await settles(0, 'the session');
    let runner = runnerOf(weighted());
    for (const what of ['the first run', 'the second run']) {
      await runOne(runner, [['a', 1, [2, 3], A]]);
      await settles(kept, what);
    }
    runner.free();
    await settles(0, 'without the runner');
    runner = runnerOf(reshaped());
    await assertRejects(() => runReshaped(runner, 2, 1, [4, 2]), /Reshape/);
    runner.free();
    await settles(0, 'after an error');
  }));

  test('onnx: the page draws during a run', STORAGE, async (log) => {
    // Products with the identity, more of them until a run is long enough for some frames.
    const size = 512;
    const identity = Float32Array.from({ length: size * size }, (_, i) => (i % (size + 1) ? 0 : 1));
    for (let count = 1; ; count *= 4) {
      const names = Array.from({ length: count + 1 }, (_, i) => `v${i}`);
      const runner = runnerOf(onnxFile({
        nodes: names.slice(1).map((name, i) => node('MatMul', [names[i], 'w'], [name])),
        inputs: [['v0', [size, size]]],
        outputs: [[names[count], [size, size]]],
        constants: [floats('w', [size, size], identity)],
      }));
      const x = Float32Array.from(identity, (_, i) => i % 7);
      const run = () => runOne(runner, [['v0', 1, [size, size], x]]);
      // The first run compiles, on this thread.
      await run();
      let frames = 0;
      let running = true;
      const frame = () => { if (running) { frames++; requestAnimationFrame(frame); } };
      requestAnimationFrame(frame);
      const start = performance.now();
      const made = await run();
      running = false;
      const time = performance.now() - start;
      assert(made.every((v, i) => v === x[i]), 'other values');
      assert(placesOf(runner).every((place) => place === 'gpu'), 'not on the GPU');
      runner.free();
      if (time < 200 && count < 1024) continue;
      log(`     ${count} products in ${time.toFixed(0)} ms, ${frames} frames`);
      assert(frames >= 2, `${frames} frames in ${time.toFixed(0)} ms`);
      return;
    }
  });
}

const get = async (url) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
};
const values = async (url) => new Float32Array(await (await get(url)).arrayBuffer());
/** The values of a tensor of a session: the suffix of the file is their type. */
const valuesOf = async (file, tensor) => (tensor.elementType === 'int32'
  ? new Int32Array(await (await get(`${file}.i32`)).arrayBuffer())
  : values(`${file}.f32`));
const text = async (url) => (await get(url)).text();

// The detectors' scores: most are below 1e-3, where a check relative to 1 takes anything small.
const SCORES = {
  'yolo11n': (i) => i >= 4 * 8400 && i < 84 * 8400,
  'yolo11n-seg': (i) => i >= 4 * 8400 && i < 84 * 8400,
  'yolox_nano': (i) => i % 85 >= 4,
};
const CLASSIFIERS = ['squeezenet1.1-7', 'mobilenetv2-12', 'resnet50-v1-12'];
const MODELS = [...CLASSIFIERS, 'yolo11n', 'yolo11n-seg', 'yolox_nano'];
/** The index of the largest value, the last of equal ones, as in onnx_models.rs. */
const top = (array) => array.reduce((best, v, i) => (v >= array[best] ? i : best), 0);

/** The models of scripts/onnx_models.py, served at `base`, against onnxruntime's outputs. */
export function addModelTests({ test, STORAGE, assert }, base, log) {
  for (const name of MODELS) {
    test(`onnx model ${name}`, STORAGE, async () => {
      const file = (suffix) => `${base}/${name}${suffix}`;
      const model = new Model(await (await get(file('.onnx'))).arrayBuffer());
      const shape = (await text(file('.shape'))).trim().split(' ').map(Number);
      const input = await values(file('.input.f32'));
      const start = performance.now();
      const session = new Session(model, { shapes: { [model.inputs[0].name]: shape } });
      const built = performance.now();
      const outputs = await session.runArrays({ [model.inputs[0].name]: input });
      const ran = performance.now();
      await session.runArrays({ [model.inputs[0].name]: input });
      log(`     ${name}: session ${(built - start).toFixed(0)} ms, first run ${(ran - built).toFixed(0)} ms, second ${(performance.now() - ran).toFixed(1)} ms`);
      // As many outputs as reference files: the file one past the last must not be there.
      const count = session.outputs.size;
      assert(count > 0, 'the session has no output');
      const beyond = await fetch(file(`.output${count}.f32`));
      await beyond.arrayBuffer();
      assert(beyond.status === 404, `the session has ${count} outputs, and there are more reference files`);
      let index = 0;
      for (const output of session.outputs.keys()) {
        const expected = await values(file(`.output${index}.f32`));
        const actual = outputs[output];
        // An infinite reference would make its own tolerance infinite.
        assert(expected.every(Number.isFinite), `${output}: a reference value that is not finite`);
        assert(actual.length === expected.length, `${output}: ${actual.length} values instead of ${expected.length}`);
        const isScore = index === 0 && SCORES[name];
        for (let i = 0; i < expected.length; i++) {
          const scale = Math.max(Math.abs(expected[i]), isScore && isScore(i) ? 1e-2 : 1);
          if (!(Math.abs(actual[i] - expected[i]) <= 1e-3 * scale)) throw new Error(`${output}: value ${i} is ${actual[i]} instead of ${expected[i]}`);
        }
        if (CLASSIFIERS.includes(name)) assert(top(actual) === top(expected), `${output}: the top class is ${top(actual)} instead of ${top(expected)}`);
        index++;
      }
      session.free();
      model.free();
    });
  }
}

/** The ONNX project's cases of scripts/onnx_conformance.py, served at `base`. */
export function addConformanceTest({ test, STORAGE, assert }, base, log) {
  test('onnx conformance', STORAGE, async () => {
    const refused = new Map();
    let message;
    for (const line of (await text(`${base}-refused.txt`)).split(/\r?\n/).filter((l) => l)) {
      if (line.startsWith(' ')) refused.set(line.trim(), message);
      else message = line;
    }
    const [count, ...names] = (await text(`${base}/manifest.txt`)).trim().split('\n');
    assert(names.length > 0 && names.length === Number(count), 'the manifest is cut');
    const wrong = [];
    // An entry of no case says nothing, and would hide that one was renamed.
    const cases = new Set(names);
    for (const name of refused.keys()) {
      if (!cases.has(name)) wrong.push(`${name}: listed as refused, but there is no such case`);
    }
    let passed = 0;
    let refusals = 0;
    for (const name of names) {
      const listed = refused.has(name);
      let session;
      try {
        const bytes = await (await get(`${base}/${name}.onnx`)).arrayBuffer();
        // Only what loading the model or making the session throws is a refusal.
        try {
          session = load(bytes);
        } catch (e) {
          if (listed && e.message.includes(refused.get(name))) refusals++;
          else wrong.push(`${name}: ${e.message}`);
          continue;
        }
        await runCase(`${base}/${name}`, session);
        if (listed) wrong.push(`${name}: listed as refused, but it runs`);
        else passed++;
      } catch (e) {
        wrong.push(`${name}: ${listed && session ? 'listed as refused, but it runs: ' : ''}${e.message}`);
      } finally {
        session?.free();
      }
    }
    log(`     ${names.length} cases, ${passed} passed, ${refusals} refused as listed`);
    assert(!wrong.length, `${wrong.length} cases: ${wrong.join('\n')}`);
  });
}

function load(bytes) {
  const model = new Model(bytes);
  try {
    return new Session(model);
  } finally {
    model.free();
  }
}

async function runCase(file, session) {
  const inputs = [...session.inputs.keys()];
  const arrays = await Promise.all([...session.inputs.values()].map((tensor, index) => valuesOf(`${file}.input${index}`, tensor)));
  const outputs = await session.runArrays(Object.fromEntries(inputs.map((name, index) => [name, arrays[index]])));
  // One line an output: its index, its name, its sizes.
  const expected = (await text(`${file}.shapes`)).trimEnd().split('\n').map((line) => line.split(' ').slice(1).join(' '));
  const shapes = [...session.outputs.values()].map((t) => [t.name, ...t.shape].join(' '));
  if (shapes.join('\n') !== expected.join('\n')) throw new Error(`the outputs are ${shapes} instead of ${expected}`);
  for (const [index, [name, tensor]] of [...session.outputs].entries()) {
    const reference = await valuesOf(`${file}.output${index}`, tensor);
    const actual = outputs[name];
    if (actual.length !== reference.length) throw new Error(`output ${index} has ${actual.length} values instead of ${reference.length}`);
    // An overflow is not defined in a shader: values that are not finite are not compared.
    const integers = tensor.elementType === 'int32';
    const at = reference.findIndex((e, i) => integers ? actual[i] !== e : Number.isFinite(e) && !(Math.abs(actual[i] - e) <= 1e-7 + 1e-3 * Math.abs(e)));
    if (at >= 0) throw new Error(`output ${index}: value ${at} is ${actual[at]} instead of ${reference[at]}`);
  }
}

const TYPES = { 1: 'float', 2: 'uint8', 3: 'int8', 4: 'uint16', 5: 'int16', 6: 'int32', 7: 'int64', 9: 'bool', 10: 'float16', 11: 'double', 12: 'uint32', 13: 'uint64', 16: 'bfloat16' };

/** The bytes of floats as numbers, `null` for other types. */
function numbers(type, bytes) {
  const { buffer } = bytes.slice();
  if (type === 1) return new Float32Array(buffer);
  if (type === 11) return new Float64Array(buffer);
  // The upper half of a float.
  if (type === 16) return new Float32Array(Uint32Array.from(new Uint16Array(buffer), (bits) => bits * 65536).buffer);
  if (type !== 10) return null;
  return Array.from(new Uint16Array(buffer), (bits) => {
    const [power, fraction] = [(bits >> 10) & 31, (bits & 1023) / 1024];
    const size = power === 31 ? (fraction ? NaN : Infinity) : power ? (1 + fraction) * 2 ** (power - 15) : fraction * 2 ** -14;
    return bits >> 15 ? -size : size;
  });
}

/** The two lists of values in a file of scripts/onnx_suite.py, `null` if one is not of numbers. */
function readCase(view) {
  let at = 24;
  const u32 = () => { at += 4; return view.getUint32(at - 4, true); };
  const u64 = () => { at += 8; return Number(view.getBigUint64(at - 8, true)); };
  const lists = [];
  while (lists.length < 2) {
    const values = [];
    for (let count = u32(); count; count--) {
      const length = u32();
      const name = new TextDecoder().decode(new Uint8Array(view.buffer, at, length));
      at += length;
      if (view.getUint8(at++) !== 1) return null;
      const type = u32();
      const shape = Array.from({ length: u32() }, u64);
      if (type === 8) return null;
      const size = u64();
      values.push({ name, type, shape, bytes: new Uint8Array(view.buffer.slice(at, at + size)) });
      at += size;
    }
    lists.push(values);
  }
  return lists;
}

/** What is wrong with an output, if anything. */
function difference([name, type, shape, bytes], expected, relative, absolute, loose = '') {
  const [is, wanted] = [`${name} ${type} [${shape}]`, `${expected.name} ${TYPES[expected.type]} [${expected.shape}]`];
  if (is !== wanted) return `${is} instead of ${wanted}`;
  const [actual, reference] = [numbers(expected.type, bytes), numbers(expected.type, expected.bytes)];
  if (!reference) return bytes.some((byte, i) => byte !== expected.bytes[i]) ? `${name}: other values` : null;
  const near = (x, y) => x === y || Object.is(x, y) || (Number.isFinite(y) && Math.abs(x - y) <= absolute + relative * Math.abs(y));
  const low = (x, y) => (loose === 'finite' && (Number.isNaN(y) || (y === -Infinity && x < -80))) || (loose === 'log 0' && y === -Infinity && Number.isFinite(x) && x < -80);
  const at = reference.findIndex((y, i) => !near(actual[i], y) && !low(actual[i], y));
  return at < 0 ? null : `${name}: value ${at} is ${actual[at]} instead of ${reference[at]}`;
}

// Of the 1802 cases of onnx_suite.rs, those whose values are all numbers. A change that makes more
// of them pass raises these.
const PASSED = 1792;
/** How many of them with every node on the GPU. */
const ON_THE_GPU = 692;
// What a shader makes of infinities and NaNs depends on the driver, as the module says. ONNX expects
// them of these cases, but with a device will do:
const LOOSE = {
  // a number below -80 for a log of 0;
  test_reduce_log_sum_empty_set_expanded: 'log 0',
  // a number below -80 for a log of 0, anything for a NaN. The others are compared, +Infinity too.
  test_log1p_special_values_float32: 'finite',
};

/** The whole ONNX suite of scripts/onnx_suite.py, served at `base`, through a runner. */
export function addSuiteTest({ test, assert }, base, log) {
  test('onnx: the suite in a runner', async () => {
    const [count, ...names] = (await text(`${base}/manifest.txt`)).trim().split('\n');
    assert(names.length > 0 && names.length === Number(count), 'the manifest is cut');
    const bytesOf = async (file) => new Uint8Array(await (await get(`${base}/${file}`)).arrayBuffer());
    const device = cs.getCurrentDevice();
    const counts = { cpu: 0, device: 0, whole: 0 };
    const wrong = [];
    let noCompute = 0;
    for (const name of names) {
      const view = new DataView((await bytesOf(`${name}.case`)).buffer);
      const [relative, absolute] = [view.getFloat64(8, true), view.getFloat64(16, true)];
      const lists = readCase(view);
      if (!lists) continue;
      const [inputs, expected] = lists;
      const run = async (runner, loose) => {
        const given = new native.OnnxValues();
        for (const v of inputs) given.add(v.name, v.type, Float64Array.from(v.shape), v.bytes);
        const values = await runner.run(given);
        const made = values.all();
        values.free();
        if (made.length !== expected.length) throw new Error(`${made.length} outputs instead of ${expected.length}`);
        const bad = expected.map((e, i) => difference(made[i], e, relative, absolute, loose)).find((what) => what);
        if (bad) throw new Error(bad);
      };
      let model;
      let runner;
      try {
        model = new native.OnnxModel(await bytesOf(`${name}.onnx`));
        runner = new native.OnnxRunner(model);
        await run(runner);
        counts.cpu++;
      } catch {
        // onnx_suite.rs says why.
        model?.free();
        continue;
      } finally {
        runner?.free();
      }
      runner = null;
      try {
        runner = native.OnnxRunner.onDevice(model, device.handle, 0);
        // The second time with what the first has compiled.
        await run(runner, LOOSE[name]);
        await run(runner, LOOSE[name]);
        counts.device++;
        const report = runner.report();
        const places = placesOf(runner);
        if (places.includes('gpu') && !places.includes('cpu')) counts.whole++;
        if (!device.compute) {
          if (places.includes('gpu')) wrong.push(`${name}: on the GPU`);
          noCompute += report.filter(([, , , why]) => why.includes('no compute shaders')).length;
        }
      } catch (e) {
        wrong.push(`${name} with a device: ${e.message ?? e}`);
      } finally {
        runner?.free();
        model.free();
      }
    }
    log(`     ${count} cases: ${counts.cpu} pass on the CPU, ${counts.device} with a device, ${counts.whole} with every node on the GPU`);
    assert(!wrong.length, `${wrong.length} cases: ${wrong.slice(0, 40).join('\n')}`);
    assert(counts.cpu === PASSED && counts.device === PASSED && counts.whole === (device.compute ? ON_THE_GPU : 0), 'the number of cases that pass changed');
    assert(device.compute || noCompute > 0, 'no node says that there are no compute shaders');
  });
}
