// compushady for the web: GPU compute on WebGPU with the same API as the Python module.
//
//   import * as compushady from 'compushady';
//   await compushady.init();
//   const shader = compushady.wgsl.compile(source);
//
// Browsers cannot block: `readback` returns a promise, `dispatch`/`copyTo` queue work (it runs
// in order, before any later readback) and the `*Submit` methods return awaitable fences.

import initWasm, * as native from './dist/compushady_wasm.js';
import * as formats from './formats.js';

export * from './formats.js';
export { formats };

export const HEAP_DEFAULT = 0;
export const HEAP_UPLOAD = 1;
export const HEAP_READBACK = 2;

export const SAMPLER_FILTER_POINT = 0;
export const SAMPLER_FILTER_LINEAR = 1;

export const SAMPLER_ADDRESS_MODE_WRAP = 0;
export const SAMPLER_ADDRESS_MODE_MIRROR = 1;
export const SAMPLER_ADDRESS_MODE_CLAMP = 2;

let currentDevice = null;
let loaded = null;

/**
 * Load the WebAssembly module and open the GPU. Await it once before using anything else.
 * `options.wasm`: URL, Response or bytes of `compushady_wasm_bg.wasm` (default: next to the module).
 */
export async function init(options = {}) {
  if (!loaded) {
    loaded = initWasm(options.wasm !== undefined ? { module_or_path: options.wasm } : undefined);
  }
  await loaded;
  if (!currentDevice) {
    currentDevice = new Device(await native.requestDevice());
  }
  return currentDevice;
}

export function getCurrentDevice() {
  if (!currentDevice) {
    throw new Error('compushady is not initialized: await compushady.init() first');
  }
  return currentDevice;
}

export function setCurrentDevice(device) {
  currentDevice = device;
}

/** Devices available to this page (WebGPU exposes one adapter). */
export function getDiscoveredDevices() {
  return currentDevice ? [currentDevice] : [];
}

export function getBackend() {
  return { name: 'wgpu', getShaderBinaryType: () => 'spirv' };
}

export class Device {
  constructor(handle) {
    this.handle = handle;
  }
  get name() {
    return this.handle.name;
  }
  get backend() {
    return this.handle.backend;
  }
  /** WebGPU validation errors collected since the last call. */
  debugMessages() {
    return this.handle.debugMessages();
  }
  /** A new, empty `CommandList`. */
  createCommandList() {
    return new CommandList(this);
  }
}

function bytes(data) {
  if (data === undefined || data === null) return new Uint8Array(0);
  if (data instanceof Uint8Array) return data;
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (Array.isArray(data)) return Uint8Array.from(data);
  if (typeof data === 'string') return new TextEncoder().encode(data);
  throw new TypeError('expected a TypedArray, DataView, ArrayBuffer, array of bytes or string');
}

// A trailing plain object carries the keyword arguments of the Python API.
function isOptions(v) {
  return v !== null && typeof v === 'object' && !ArrayBuffer.isView(v) && !(v instanceof Device);
}

function opt(options, snake, fallback) {
  const camel = snake.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
  if (options[snake] !== undefined) return options[snake];
  if (options[camel] !== undefined) return options[camel];
  return fallback;
}

const REGION = ['size', 'src_offset', 'dst_offset', 'width', 'height', 'depth', 'src_x', 'src_y', 'src_z',
  'dst_x', 'dst_y', 'dst_z', 'src_slice', 'dst_slice'];

function region(options = {}) {
  return Float64Array.from(REGION, (k) => opt(options, k, 0));
}

/** Completion of queued GPU work: `done`, `wait()`, or simply `await fence`. */
export class Fence {
  constructor(handle) {
    this.handle = handle;
  }
  get done() {
    return this.handle.done;
  }
  wait() {
    return this.handle.wait();
  }
  then(resolve, reject) {
    return this.wait().then(resolve, reject);
  }
}

export class Resource {
  get size() {
    return this.handle.size;
  }
  get heapSize() {
    return this.handle.heapSize;
  }
  get heapType() {
    return this.handle.heapType;
  }
  get rowPitch() {
    return this.handle.rowPitch;
  }
  /** GPU copy (buffer↔buffer, buffer↔texture, texture↔texture); `region` as in Python's `copy_to`. */
  copyTo(destination, region_ = {}) {
    this.handle.copyTo(destination.handle, region(region_));
  }
  /** Queue `copyTo`, returning a `Fence`. */
  copyToSubmit(destination, region_ = {}) {
    return new Fence(this.handle.copyToSubmit(destination.handle, region(region_)));
  }
  async copyToAsync(destination, region_ = {}) {
    await this.copyToSubmit(destination, region_).wait();
  }
}

export class Buffer extends Resource {
  /** `new Buffer(size, heapType, stride, format)` or `new Buffer(size, {heap_type, stride, format, device})`. */
  constructor(size, heapType = HEAP_DEFAULT, stride = 0, format = 0, device = undefined) {
    super();
    if (isOptions(heapType)) {
      const o = heapType;
      ({ heapType, stride, format, device } = {
        heapType: opt(o, 'heap_type', HEAP_DEFAULT), stride: opt(o, 'stride', 0), format: opt(o, 'format', 0), device: o.device,
      });
    }
    this.device = device || getCurrentDevice();
    this.handle = this.device.handle.createBuffer(size, heapType, stride, format);
  }
  upload(data, offset = 0) {
    this.handle.upload(bytes(data), offset);
  }
  upload2d(data, pitch, width, height, bytesPerPixel) {
    this.handle.upload2d(bytes(data), pitch, width, height, bytesPerPixel);
  }
  uploadChunked(data, stride, filler) {
    this.handle.uploadChunked(bytes(data), stride, bytes(filler));
  }
  /** Resolves to a `Uint8Array` with `size` bytes at `offset` (0 = up to the end). */
  readback(size = 0, offset = 0) {
    return this.handle.readback(size, offset);
  }
  /** Resolves to tightly packed rows read from a buffer laid out with `pitch` bytes per row. */
  async readback2d(pitch, width, height, bytesPerPixel) {
    const row = width * bytesPerPixel;
    const data = await this.readback(pitch * (height - 1) + row, 0);
    const out = new Uint8Array(row * height);
    for (let y = 0; y < height; y++) {
      out.set(data.subarray(y * pitch, y * pitch + row), y * row);
    }
    return out;
  }
}

function texture(self, dimension, width, height, depth, format, options) {
  self.device = options.device || getCurrentDevice();
  self.handle = self.device.handle.createTexture(dimension, width, height, depth, format, opt(options, 'slices', 1));
}

export class Texture1D extends Resource {
  constructor(width, format, options = {}) {
    super();
    texture(this, 1, width, 1, 1, format, options);
  }
  get width() {
    return this.handle.width;
  }
  get slices() {
    return this.handle.slices;
  }
}

export class Texture2D extends Resource {
  constructor(width, height, format, options = {}) {
    super();
    texture(this, 2, width, height, 1, format, options);
  }
  get width() {
    return this.handle.width;
  }
  get height() {
    return this.handle.height;
  }
  get slices() {
    return this.handle.slices;
  }
}

export class Texture3D extends Resource {
  constructor(width, height, depth, format, options = {}) {
    super();
    texture(this, 3, width, height, depth, format, options);
  }
  get width() {
    return this.handle.width;
  }
  get height() {
    return this.handle.height;
  }
  get depth() {
    return this.handle.depth;
  }
}

export class Sampler {
  /** `new Sampler(addressU, addressV, addressW, filterMin, filterMag)` or `new Sampler({address_mode_u, ..., filter_min, filter_mag})`. */
  constructor(addressModeU = SAMPLER_ADDRESS_MODE_WRAP, addressModeV = SAMPLER_ADDRESS_MODE_WRAP,
    addressModeW = SAMPLER_ADDRESS_MODE_WRAP, filterMin = SAMPLER_FILTER_POINT, filterMag = SAMPLER_FILTER_POINT, device = undefined) {
    if (isOptions(addressModeU)) {
      const o = addressModeU;
      addressModeU = opt(o, 'address_mode_u', SAMPLER_ADDRESS_MODE_WRAP);
      addressModeV = opt(o, 'address_mode_v', SAMPLER_ADDRESS_MODE_WRAP);
      addressModeW = opt(o, 'address_mode_w', SAMPLER_ADDRESS_MODE_WRAP);
      filterMin = opt(o, 'filter_min', SAMPLER_FILTER_POINT);
      filterMag = opt(o, 'filter_mag', SAMPLER_FILTER_POINT);
      device = o.device;
    }
    this.device = device || getCurrentDevice();
    this.handle = this.device.handle.createSampler(addressModeU, addressModeV, addressModeW, filterMin, filterMag);
  }
}

export class Compute {
  /** `new Compute(shader, {cbv, srv, uav, samplers, push_size, bindless, max_bindless, device})`. */
  constructor(shader, options = {}) {
    this.device = options.device || getCurrentDevice();
    const bindings = new native.Bindings();
    for (const r of opt(options, 'cbv', [])) bindings.cbv(r.handle);
    for (const r of opt(options, 'srv', [])) bindings.srv(r.handle);
    for (const r of opt(options, 'uav', [])) bindings.uav(r.handle);
    for (const s of opt(options, 'samplers', [])) bindings.sampler(s.handle);
    const bindless = opt(options, 'bindless', false) ? opt(options, 'max_bindless', 64) : 0;
    try {
      this.handle = this.device.handle.createCompute(shader.handle, bindings, opt(options, 'push_size', 0), bindless);
    } finally {
      bindings.free();
    }
  }
  /** Queue a dispatch of `x * y * z` thread groups. */
  dispatch(x, y, z, push = undefined) {
    this.handle.dispatch(x, y, z, bytes(push));
  }
  dispatchSubmit(x, y, z, push = undefined) {
    return new Fence(this.handle.dispatchSubmit(x, y, z, bytes(push)));
  }
  async dispatchAsync(x, y, z, push = undefined) {
    await this.dispatchSubmit(x, y, z, push).wait();
  }
  dispatchIndirect(indirectBuffer, offset = 0, push = undefined) {
    this.handle.dispatchIndirect(indirectBuffer.handle, offset, bytes(push));
  }
  dispatchIndirectSubmit(indirectBuffer, offset = 0, push = undefined) {
    return new Fence(this.handle.dispatchIndirectSubmit(indirectBuffer.handle, offset, bytes(push)));
  }
  async dispatchIndirectAsync(indirectBuffer, offset = 0, push = undefined) {
    await this.dispatchIndirectSubmit(indirectBuffer, offset, push).wait();
  }
  bindCbv(index, resource) {
    this.handle.bindCbv(index, resource.handle);
  }
  bindSrv(index, resource) {
    this.handle.bindSrv(index, resource.handle);
  }
  bindUav(index, resource) {
    this.handle.bindUav(index, resource.handle);
  }
}

export class Rasterizer {
  /**
   * `new Rasterizer(vs, ps, {rtv, dsv, cbv, srv, uav, samplers, push_size, wireframe, ccw, device})`:
   * a vertex and a pixel shader drawing triangle lists (no vertex buffers: vertex shaders use the
   * vertex/instance index) into `rtv` (2D textures of the same size) and an optional `dsv`
   * (a `D32_FLOAT` texture: depth test less, depth writes). Back faces are culled, clockwise is
   * front unless `ccw`; clip space is y-up.
   */
  constructor(vs, ps, options = {}) {
    this.device = options.device || getCurrentDevice();
    const bindings = new native.Bindings();
    for (const r of opt(options, 'rtv', [])) bindings.rtv(r.handle);
    const dsv = opt(options, 'dsv', null);
    if (dsv) bindings.dsv(dsv.handle);
    for (const r of opt(options, 'cbv', [])) bindings.cbv(r.handle);
    for (const r of opt(options, 'srv', [])) bindings.srv(r.handle);
    for (const r of opt(options, 'uav', [])) bindings.uav(r.handle);
    for (const s of opt(options, 'samplers', [])) bindings.sampler(s.handle);
    try {
      this.handle = this.device.handle.createRasterizer(
        vs.handle,
        ps.handle,
        bindings,
        opt(options, 'push_size', 0),
        !!opt(options, 'wireframe', false),
        !!opt(options, 'ccw', false),
      );
    } finally {
      bindings.free();
    }
  }
  /** Queue a draw of `numVertices` vertices (a triangle list), `numInstances` times. */
  draw(numVertices, numInstances = 1, startVertex = 0, startInstance = 0, push = undefined) {
    this.handle.draw(numVertices, numInstances, startVertex, startInstance, bytes(push));
  }
  drawSubmit(numVertices, numInstances = 1, startVertex = 0, startInstance = 0, push = undefined) {
    return new Fence(this.handle.drawSubmit(numVertices, numInstances, startVertex, startInstance, bytes(push)));
  }
  async drawAsync(numVertices, numInstances = 1, startVertex = 0, startInstance = 0, push = undefined) {
    await this.drawSubmit(numVertices, numInstances, startVertex, startInstance, push).wait();
  }
  /** Queue a clear of the render targets to `color` and of the depth target to 1. */
  clear(color = [0, 0, 0, 0]) {
    this.handle.clear(new Float32Array(color));
  }
  clearSubmit(color = [0, 0, 0, 0]) {
    return new Fence(this.handle.clearSubmit(new Float32Array(color)));
  }
  bindCbv(index, resource) {
    this.handle.bindCbv(index, resource.handle);
  }
  bindSrv(index, resource) {
    this.handle.bindSrv(index, resource.handle);
  }
  bindUav(index, resource) {
    this.handle.bindUav(index, resource.handle);
  }
}

/**
 * Many operations recorded, then submitted as one unit with `submit()`; compushady inserts the
 * barriers between them from what each one binds. Each command uses the resources its pipeline is
 * bound to when it is recorded (a later `bindUav` only affects later commands). The list cannot
 * be used after `submit`. There is no ray tracing on WebGPU, so no `buildTlas` or `dispatchRays`.
 */
export class CommandList {
  constructor(device = undefined) {
    this.device = device || getCurrentDevice();
    this.handle = this.device.handle.createCommandList();
  }
  dispatch(compute, x, y, z, push = undefined) {
    this.handle.dispatch(compute.handle, x, y, z, bytes(push));
  }
  dispatchIndirect(compute, indirectBuffer, offset = 0, push = undefined) {
    this.handle.dispatchIndirect(compute.handle, indirectBuffer.handle, offset, bytes(push));
  }
  draw(rasterizer, numVertices, numInstances = 1, startVertex = 0, startInstance = 0, push = undefined) {
    this.handle.draw(rasterizer.handle, numVertices, numInstances, startVertex, startInstance, bytes(push));
  }
  drawIndirect(rasterizer, indirectBuffer, offset = 0, drawCount = 1, stride = 16, push = undefined) {
    this.handle.drawIndirect(rasterizer.handle, indirectBuffer.handle, offset, drawCount, stride, bytes(push));
  }
  clear(rasterizer, color = [0, 0, 0, 0]) {
    this.handle.clear(rasterizer.handle, new Float32Array(color));
  }
  /** GPU copy; `region` as in `Resource.copyTo`. */
  copy(source, destination, region_ = {}) {
    this.handle.copy(source.handle, destination.handle, region(region_));
  }
  /** Make the next use of each resource wait for everything recorded before it. */
  barrier(...resources) {
    for (const r of resources) this.handle.barrier(r.handle);
  }
  /** Submit the list; resolves when its work is done. The list cannot be used afterwards. */
  async submit() {
    await new Fence(this.handle.submit()).wait();
  }
}

export class Swapchain {
  /** Present to a `<canvas>` (or `OffscreenCanvas`); its current width/height is the swapchain size. */
  constructor(canvas, format = formats.B8G8R8A8_UNORM, numBuffers = 3, device = undefined) {
    this.device = device || getCurrentDevice();
    this.canvas = canvas;
    this.handle = this.device.handle.createSwapchain(canvas, format, numBuffers, canvas.width, canvas.height);
  }
  get width() {
    return this.handle.width;
  }
  get height() {
    return this.handle.height;
  }
  /** Copy `texture` to the canvas at `(x, y)` (converting its format when needed). */
  present(texture, x = 0, y = 0) {
    this.handle.present(texture.handle, x, y);
  }
}

export class Shader {
  constructor(handle) {
    this.handle = handle;
  }
  get code() {
    return this.handle.code;
  }
}

function compiler(method) {
  return {
    compile(source, entryPoint = 'main', device = undefined) {
      const d = device || getCurrentDevice();
      return new Shader(d.handle[method](source, entryPoint));
    },
  };
}

/** `wgsl.compile(source, entryPoint = 'main')` */
export const wgsl = compiler('compileWgsl');
/** `glsl.compile(source, entryPoint = 'main')` (compute shaders) */
export const glsl = compiler('compileGlsl');
/** `spirv.load(bytes)`: precompiled SPIR-V following compushady's binding model. */
export const spirv = {
  load(code) {
    return new Shader(native.Shader.fromSpirv(bytes(code)));
  },
};

export const shaders = { wgsl, glsl, spirv };
