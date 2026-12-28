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
/** y = relu(a + w), with weights in buffers of their own. */
const weighted = () => onnxFile({
  nodes: [node('Add', ['a', 'w'], ['sum']), node('Relu', ['sum'], ['y'])],
  inputs: [['a', [2, 3]]],
  outputs: [['y', [2, 3]]],
  constants: [floats('w', [2, 3], [1, 1, 1, 1, 1, 1])],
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

/** The whole ONNX suite of scripts/onnx_suite.py, served at `base`, through a runner. */
export function addSuiteTest({ test, assert }, base, log) {
  test('onnx: the suite in a runner', async () => {
    const names = (await (await fetch(`${base}/manifest.txt`)).text()).split('\n').filter(Boolean).slice(1);
    const bytesOf = async (file) => new Uint8Array(await (await fetch(`${base}/${file}`)).arrayBuffer());
    const TYPES = { 1: 'float', 2: 'uint8', 3: 'int8', 4: 'uint16', 5: 'int16', 6: 'int32', 7: 'int64', 9: 'bool', 10: 'float16', 11: 'double', 12: 'uint32', 13: 'uint64', 16: 'bfloat16' };
    class Odd extends Error {}
    function values(view, at) {
      const u32 = () => { at += 4; return view.getUint32(at - 4, true); };
      const u64 = () => { at += 8; return Number(view.getBigUint64(at - 8, true)); };
      const named = [];
      for (let n = u32(); n; n--) {
        const length = u32();
        const name = new TextDecoder().decode(new Uint8Array(view.buffer, at, length));
        at += length;
        if (view.getUint8(at++) !== 1) throw new Odd();
        const type = u32();
        const shape = Array.from({ length: u32() }, u64);
        if (type === 8) throw new Odd();
        const size = u64();
        named.push({ name, type, shape, bytes: new Uint8Array(view.buffer.slice(at, at + size)) });
        at += size;
      }
      return [named, at];
    }
    const device = cs.getCurrentDevice();
    const counts = { cpu: 0, gpu: 0, whole: 0, odd: 0, refused: 0 };
    const wrong = [];
    for (const name of names) {
      const view = new DataView((await bytesOf(`${name}.case`)).buffer);
      const [relative, absolute] = [view.getFloat64(8, true), view.getFloat64(16, true)];
      let inputs, expected, at, model;
      try {
        [inputs, at] = values(view, 24);
        [expected] = values(view, at);
      } catch (e) { if (!(e instanceof Odd)) throw e; counts.odd++; continue; }
      const native = await import('../dist/compushady_wasm.js');
      for (const place of ['cpu', 'gpu']) {
        let runner;
        try {
          model = new native.OnnxModel(await bytesOf(`${name}.onnx`));
          runner = place === 'cpu' ? new native.OnnxRunner(model) : native.OnnxRunner.onDevice(model, device.handle ?? device.native, 0);
        } catch (e) { if (place === 'cpu') counts.refused++; else wrong.push(`${name}: ${e}`); break; }
        const given = new native.OnnxValues();
        for (const v of inputs) given.add(v.name, v.type, Float64Array.from(v.shape), v.bytes);
        let made;
        try { made = (await runner.run(given)).all(); } catch (e) { if (place === 'cpu') { counts.refused++; break; } wrong.push(`${name}: ${e}`); continue; }
        let bad = null;
        expected.forEach((e, i) => {
          const [, type, shape, bytes] = made[i];
          if (type !== TYPES[e.type] || String([...shape]) !== String(e.shape)) { bad = `${type} ${shape} for ${TYPES[e.type]} ${e.shape}`; return; }
          const list = e.type === 1 ? Float32Array : e.type === 11 ? Float64Array : null;
          if (!list) { if (e.type !== 10 && e.type !== 16 && bytes.some((b, k) => b !== e.bytes[k])) bad = 'other values'; return; }
          const [a, b] = [new list(bytes.slice().buffer), new list(e.bytes.buffer)];
          b.forEach((y, k) => { const x = a[k]; if (!(Object.is(x, y) || x === y || (Number.isFinite(y) && Math.abs(x - y) <= absolute + relative * Math.abs(y)))) bad = `value ${k} is ${x} instead of ${y}`; });
        });
        if (bad) { wrong.push(`${name} on the ${place}: ${bad}`); continue; }
        counts[place]++;
        const places = runner.report().map((node) => node[2]);
        if (place === 'gpu' && places.includes('gpu') && !places.includes('cpu')) counts.whole++;
        runner.free();
      }
      model?.free();
    }
    log(`onnx suite: ${JSON.stringify(counts)}, ${wrong.length} wrong`);
    assert(!wrong.length, wrong.slice(0, 40).join('\n'));
  });
}
