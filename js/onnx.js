// compushady/onnx: ONNX vision models on the GPU, as Python's `compushady.onnx`.
//
//   import * as compushady from 'compushady';
//   import { Model, Session } from 'compushady/onnx';
//   await compushady.init();
//   const file = await fetch('yolo11n.onnx');
//   const session = new Session(new Model(await file.arrayBuffer()));
//   const { output0 } = await session.runArrays({ images: pixels }); // Float32Array in and out
//
// It needs WebGPU: WebGL2 has no compute shaders.

import * as native from './dist/compushady_wasm.js';
import { Buffer, CommandList, Fence, HEAP_READBACK, HEAP_UPLOAD, getCurrentDevice } from './compushady.js';

const ORDERS = ['rgb', 'bgr'];
const FITS = ['stretch', 'letterbox'];

function choice(names, value, what) {
  const index = names.indexOf(value);
  if (index < 0) throw new TypeError(`${what} is one of ${names.join(', ')}, not ${JSON.stringify(value)}`);
  return index;
}

/** The wasm object of a `Model` or a `Session`, which `free` takes away. */
function live(owner, what) {
  if (!owner.handle) throw new Error(`the ${what} was freed`);
  return owner.handle;
}

const valueInfos = (values) => values.map(([name, elementType, shape]) => ({ name, elementType, shape }));

/** A parsed `.onnx` file, from its bytes (an `ArrayBuffer` or a view of one). It belongs to no
 * device. A model that `Session` refuses can still be described. */
export class Model {
  constructor(source) {
    if (!(source instanceof ArrayBuffer) && !ArrayBuffer.isView(source)) {
      throw new TypeError("a Model takes the file's bytes: new Model(await (await fetch(url)).arrayBuffer())");
    }
    getCurrentDevice(); // `init` loads the WebAssembly module this needs
    const bytes = source instanceof ArrayBuffer ? new Uint8Array(source) : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
    this.handle = new native.OnnxModel(bytes);
  }
  /** What the caller fills, in the file's order: an array of `{name, elementType, shape}`.
   * `elementType` is ONNX's name of it (`'float'`). `shape` has a string (its name in the file, or
   * `'?'`) for a dimension the model leaves open, and is null when the file gives none. */
  get inputs() {
    return valueInfos(live(this, 'model').values(false));
  }
  get outputs() {
    return valueInfos(live(this, 'model').values(true));
  }
  /** The operators the model uses, supported or not: an array of `{name, opset, count}`. */
  get operators() {
    return live(this, 'model').operators().map(([name, opset, count]) => ({ name, opset, count }));
  }
  /** Give the memory back now, not when the garbage collector runs, for the next models: the memory
   * of the WebAssembly module never shrinks, and loading takes about twice the file's size of it.
   * Sessions made from the model keep working. The model cannot be used afterwards. */
  free() {
    this.handle?.free();
    this.handle = null;
  }
}

/** An input or an output of a `Session`: `name`, `shape`, `buffer`, a `Buffer` in ONNX order in the
 * default heap, and `elementType`, what it holds: `'float'` (32 bits), or `'int32'` also where the
 * model has int64. An output that only reshapes an input, or another output, has the same memory as
 * it. */
export class Tensor {
  constructor(session, isOutput, index, name) {
    this.name = name;
    this.shape = Array.from(session.handle.shape(isOutput, index));
    this.elementType = session.handle.elementType(isOutput, index);
    this.buffer = Object.create(Buffer.prototype);
    this.buffer.device = session.device;
    this.buffer.handle = session.handle.buffer(isOutput, index);
    this._at = [session, isOutput, index];
  }
}

/** The array that `runArrays` takes and gives for a tensor. */
const arrayOf = (tensor) => (tensor.elementType === 'int32' ? Int32Array : Float32Array);

/** The tensor as the texture passes take it. */
function placeOf(tensor) {
  const [session, isOutput, index] = tensor._at;
  return [live(session, 'session'), isOutput, index];
}

function tensors(session, isOutput) {
  // A Map: an object would put names that are numbers, which exporters write, before the others.
  return new Map(session.handle.names(isOutput).map((name, index) => [name, new Tensor(session, isOutput, index, name)]));
}

/** `model` compiled for a device. `options.shapes` gives the inputs whose dimensions the model
 * leaves open a shape: `{ images: [1, 3, 640, 640] }`, or a Map; `options.device` is the current one
 * unless given. `inputs` and `outputs` are Maps of `Tensor` by name, in the model's order.
 *
 * It throws for a model that cannot run, naming every operator that is missing. What only the
 * browser finds (no memory left for a buffer, say) rejects the first `await` of a run. */
export class Session {
  constructor(model, options = {}) {
    if (!(model instanceof Model)) throw new TypeError('a Session takes a Model: new Session(new Model(bytes))');
    const source = live(model, 'model');
    this.device = options.device || getCurrentDevice();
    const given = options.shapes ?? {};
    const shapes = new native.OnnxShapes();
    try {
      for (const [name, sizes] of given instanceof Map ? given : Object.entries(given)) shapes.add(name, Float64Array.from(sizes));
      this.handle = new native.OnnxSession(this.device.handle, source, shapes);
    } finally {
      shapes.free();
    }
    this.inputs = tensors(this, false);
    this.outputs = tensors(this, true);
  }
  /** One label for each dispatch, in order: the operator and the node's name. */
  get kernelLabels() {
    return live(this, 'session').kernelLabels();
  }
  /** Append the model's dispatches to `list`, between the caller's own passes. */
  record(list) {
    live(this, 'session').record(list.handle);
  }
  /** Queue a run of the model on what the input buffers hold. A later copy or `readback` sees the
   * results without waiting. */
  run() {
    live(this, 'session').run();
  }
  /** `run` that returns a `Fence`: await it for completion. */
  runSubmit() {
    return new Fence(live(this, 'session').runSubmit());
  }
  /** Run the model on an array for each input, by name, and resolve to an object with a new one for
   * each output: a `Float32Array`, or an `Int32Array` where `elementType` is `'int32'`. The arrays
   * are read before this returns, and calls may overlap. */
  async runArrays(arrays) {
    live(this, 'session');
    const names = Object.keys(arrays);
    if (names.length !== this.inputs.size || !names.every((name) => this.inputs.has(name))) {
      throw new TypeError(`the inputs are ${[...this.inputs.keys()].join(', ')}, not ${names.join(', ')}`);
    }
    for (const tensor of this.inputs.values()) {
      const { name, shape } = tensor;
      const array = arrays[name];
      const kind = arrayOf(tensor);
      const count = shape.reduce((a, b) => a * b, 1);
      if (!(array instanceof kind)) throw new TypeError(`the input ${name} takes ${kind === Int32Array ? 'an Int32Array' : 'a Float32Array'}`);
      if (array.length !== count) throw new RangeError(`the input ${name} is [${shape}], ${count} values, not ${array.length}`);
    }
    const list = new CommandList(this.device);
    const staging = [];
    const buffer = (tensor, heap) => {
      staging.push(new Buffer(tensor.buffer.size, heap, 0, 0, this.device));
      return staging[staging.length - 1];
    };
    try {
      for (const tensor of this.inputs.values()) {
        const upload = buffer(tensor, HEAP_UPLOAD);
        upload.upload(arrays[tensor.name]);
        list.copy(upload, tensor.buffer);
      }
      this.record(list);
      const reads = [];
      for (const tensor of this.outputs.values()) {
        const readback = buffer(tensor, HEAP_READBACK);
        list.copy(tensor.buffer, readback);
        reads.push([tensor, readback]);
      }
      const done = list.submit();
      const read = await Promise.all([done, ...reads.map(([, readback]) => readback.readback())]);
      return Object.fromEntries(reads.map(([tensor], index) => {
        const data = read[index + 1];
        return [tensor.name, new (arrayOf(tensor))(data.buffer, data.byteOffset, data.byteLength / 4)];
      }));
    } finally {
      for (const b of staging) b.handle.free();
      // A list that was not submitted holds them too.
      list.handle.free();
    }
  }
  /** Give the pipelines, the weights and the buffers between the model's nodes back now, not when
   * the garbage collector runs. Runs already queued complete, and the buffers of `inputs` and
   * `outputs` stay. The session cannot be used afterwards. */
  free() {
    this.handle?.free();
    this.handle = null;
  }
}

/** Writes `texture` into `tensor`, an input `[1, 3, H, W]` or `[3, H, W]` of a session: resized,
 * normalised, channels in `order` (`'rgb'` or `'bgr'`).
 *
 * `fit` is `'stretch'`, or `'letterbox'`: as large as the proportions allow, the rest filled with
 * `pad` (a value as the texture gives it: YOLO models take 114 / 255), in the middle when `centered`
 * and at the top left otherwise. The input gets `(value - mean) / std` with the values of the
 * texture, 0 to 1 for the UNORM formats: a model that wants 0 to 255 has a `std` of 1 / 255. */
export class TextureToTensor {
  constructor(texture, tensor, { fit = 'stretch', pad = 0, centered = true, order = 'rgb', mean = [0, 0, 0], std = [1, 1, 1] } = {}) {
    const letterbox = choice(FITS, fit, 'fit') === 1;
    pad ??= 0;
    if (!Number.isFinite(pad)) throw new TypeError(`pad is a finite number, not ${typeof pad === 'number' ? pad : JSON.stringify(pad)}`);
    this.handle = new native.OnnxTextureToTensor(texture.handle, ...placeOf(tensor), letterbox ? pad : undefined, centered,
      choice(ORDERS, order, 'order'), Float32Array.from(mean), Float32Array.from(std));
  }
  /** Read another texture of the same size and format from now on (a video's next frame). */
  setTexture(texture) {
    this.handle.setTexture(texture.handle);
  }
  /** Where the picture is in the input, in its pixels: all of it unless letterboxed. */
  get placement() {
    const [x, y, width, height] = this.handle.placement();
    return { x, y, width, height };
  }
  /** The point `[x, y]` of the texture, in its pixels, that is at (`x`, `y`) of the input: puts a
   * detector's boxes back on the picture. */
  texturePoint(x, y) {
    return Array.from(this.handle.texturePoint(x, y));
  }
  /** Append the pass to `list`, before `Session.record`. */
  record(list) {
    this.handle.record(list.handle);
  }
}

/** Writes `tensor`, an output `[1, C, H, W]` or `[C, H, W]` of 1, 3 or 4 channels, into `texture`, of
 * the same size: `value * scale + offset`, both in the order of the tensor's channels, which is
 * `order` (`'rgb'` or `'bgr'`). */
export class TensorToTexture {
  constructor(tensor, texture, { order = 'rgb', scale = [1, 1, 1, 1], offset = [0, 0, 0, 0] } = {}) {
    this.handle = new native.OnnxTensorToTexture(...placeOf(tensor), texture.handle, choice(ORDERS, order, 'order'),
      Float32Array.from(scale), Float32Array.from(offset));
  }
  /** Write another texture of the same size and format from now on. */
  setTexture(texture) {
    this.handle.setTexture(texture.handle);
  }
  /** Append the pass to `list`, after `Session.record`. */
  record(list) {
    this.handle.record(list.handle);
  }
}
