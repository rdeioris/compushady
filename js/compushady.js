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
export const SAMPLER_ADDRESS_MODE_BORDER = 3;

export const SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK = 0;
export const SAMPLER_BORDER_COLOR_OPAQUE_BLACK = 1;
export const SAMPLER_BORDER_COLOR_OPAQUE_WHITE = 2;

export const PLANE_ALL = 0;
export const PLANE_DEPTH = 1;
export const PLANE_STENCIL = 2;
export const PLANE_Y = 3;
export const PLANE_UV = 4;

/** At most this many dynamic constant buffers per pipeline (`dynamicCbv`). */
export const MAX_DYNAMIC_CBV = 8;
/** Dynamic offsets (`CommandList.setDynamicOffsets`) are multiples of this. */
export const DYNAMIC_OFFSET_ALIGNMENT = 256;

let currentDevice = null;
let loaded = null;

/** The GPU device was lost (removed, hung, reset): every later call on it throws this. `report` is
 * null, or `{list, openGroups, lastCompleted, faultAddress, faultResources, details, queue}` with breadcrumbs. */
export class DeviceLost extends Error {
  constructor(message, reason, report) {
    super(message);
    this.name = 'DeviceLost';
    this.reason = reason;
    this.report = report;
  }
}

/**
 * Load the WebAssembly module and open the GPU. Await it once before using anything else.
 * `options.wasm`: URL, Response or bytes of `compushady_wasm_bg.wasm` (default: next to the module).
 * `options.breadcrumbs`: the current device makes a lost device's `DeviceLost.report` available
 * (there is no `COMPUSHADY_BREADCRUMBS` in a browser); it applies to the first `init` only.
 * `options.backend`: `'webgpu'` or `'webgl2'` (default: WebGPU, WebGL2 where there is none);
 * the first `init` only.
 */
export async function init(options = {}) {
  if (!loaded) {
    loaded = initWasm(options.wasm !== undefined ? { module_or_path: options.wasm } : undefined)
      .then(() => native.setDeviceLostClass(DeviceLost));
  }
  await loaded;
  if (!currentDevice) {
    currentDevice = new Device(await native.requestDevice(options.breadcrumbs ?? undefined, options.backend ?? undefined));
  }
  return currentDevice;
}

/**
 * A new device (not made current), on `options.backend` as in `init`. `options.breadcrumbs` makes
 * a lost device's `DeviceLost.report` available (there is no `COMPUSHADY_BREADCRUMBS` in a browser).
 */
export async function requestDevice(options = {}) {
  // The current device keeps its own options.
  await init({ wasm: options.wasm });
  return new Device(await native.requestDevice(options.breadcrumbs ?? undefined, options.backend ?? undefined));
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

/** Devices available to this page (a browser exposes one). */
export function getDiscoveredDevices() {
  return currentDevice ? [currentDevice] : [];
}

/** The backend of the current device (`'webgpu'` before `init`). */
export function getBackend() {
  return { name: currentDevice ? currentDevice.backend : 'webgpu', getShaderBinaryType: () => 'spirv' };
}

const CAPS = ['sampled', 'filterable', 'storage', 'storageReadWrite', 'render', 'blend', 'depth', 'copy'];

/** The sample counts a `Texture2D` of `format` can have on `device` (default: the current one):
 * 1, then those of 2, 4 and 8 it can be drawn into with (WebGPU: 4). */
export function getSampleCounts(format, device = undefined) {
  return Array.from((device || getCurrentDevice()).handle.sampleCounts(format));
}

/** What `format` can do on `device` (default: the current one). */
export function getFormatCaps(format, device = undefined) {
  const bits = (device || getCurrentDevice()).handle.formatCaps(format);
  return Object.fromEntries(CAPS.map((name, i) => [name, (bits & (1 << i)) !== 0]));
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
  /** Compute pipelines: false on WebGL2, which only rasterizes. */
  get compute() {
    return this.handle.compute;
  }
  /** WebGPU validation errors collected since the last call. */
  debugMessages() {
    return this.handle.debugMessages();
  }
  /** A new, empty `CommandList` for a queue of `kind` (`'main'`, the default, `'compute'` or
   * `'copy'`): `createCommandList('compute')`, or `{ kind, reusable }`, where `reusable: true`
   * makes a list that `finish()` closes for reuse. */
  createCommandList(options = undefined) {
    return new CommandList({ ...(typeof options === 'string' ? { kind: options } : options), device: this });
  }
  /** The device's `Queue` of `kind` (`'main'`, `'compute'` or `'copy'`). WebGPU has one queue:
   * the compute and copy queues alias it (`hasAsyncCompute` and `hasCopyQueue` are false). */
  queue(kind) {
    return new Queue(this, this.handle.queue(named(QUEUE_KINDS, kind, 'queue kind')));
  }
  /** Resolves when the work submitted so far on every queue is done. */
  waitIdle() {
    return this.handle.waitIdle();
  }
  /** Compute lists run concurrently with the main queue (always false in browsers). */
  get hasAsyncCompute() {
    return this.handle.hasAsyncCompute;
  }
  /** Copy lists run concurrently with the main queue (always false in browsers). */
  get hasCopyQueue() {
    return this.handle.hasCopyQueue;
  }
  /** Copy lists can write and resolve timestamps. */
  get hasCopyTimestamps() {
    return this.handle.hasCopyTimestamps;
  }
  /** Pipelines take `dynamicCbv` (true on WebGPU). */
  /** Pipelines read vertex buffers (`vertexBuffers`, `CommandList.setVertexBuffer`). */
  get hasVertexBuffers() {
    return this.handle.hasVertexBuffers;
  }
  get hasDynamicConstantBuffers() {
    return this.handle.hasDynamicConstantBuffers;
  }
  /** What every buffer view offset (`Buffer.view`) is a multiple of (256 on WebGPU). */
  get minBufferViewOffsetAlignment() {
    return this.handle.minBufferViewOffsetAlignment;
  }
  /** Whether `new CommandList({ reusable: true })` works on this device. */
  get hasReusableLists() {
    return this.handle.hasReusableLists;
  }
  /** `count` timestamp slots for `CommandList.writeTimestamp` (throws Unsupported without `hasTimestamps`). */
  createTimestamps(count) {
    return new Timestamps(this.handle.createTimestamps(count));
  }
  /** Nanoseconds per tick of resolved timestamps (0 without timestamps). */
  get timestampPeriodNs() {
    return this.handle.timestampPeriodNs;
  }
  get hasTimestamps() {
    return this.handle.hasTimestamps;
  }
  /** 64-bit integer atomics on storage buffers (always false in browsers). */
  get hasInt64Atomics() {
    return this.handle.hasInt64Atomics;
  }
  /** 64-bit integer atomics on group-shared memory too (always false in browsers). */
  get hasInt64AtomicsShared() {
    return this.handle.hasInt64AtomicsShared;
  }
  /** The device was lost: every later call on it throws `DeviceLost`. */
  get isLost() {
    return this.handle.isLost;
  }
  /** Mark the device lost, as the GPU would (tests). */
  _debugLose(reason) {
    this.handle._debugLose(reason);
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
  'dst_x', 'dst_y', 'dst_z', 'src_slice', 'dst_slice', 'src_mip', 'dst_mip', 'src_plane', 'dst_plane'];

function region(options = {}) {
  return Float64Array.from(REGION, (k) => opt(options, k, 0));
}

// Raster state names; the order of each array is the numbering of the wasm layer.
const BLEND_FACTORS = ['zero', 'one', 'src', 'one-minus-src', 'src-alpha', 'one-minus-src-alpha', 'dst', 'one-minus-dst',
  'dst-alpha', 'one-minus-dst-alpha', 'src-alpha-saturated', 'constant', 'one-minus-constant', 'src1', 'one-minus-src1',
  'src1-alpha', 'one-minus-src1-alpha'];
const BLEND_OPS = ['add', 'subtract', 'reverse-subtract', 'min', 'max'];
const COMPARE_OPS = ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always'];
const CULL_MODES = ['none', 'front', 'back'];
const TOPOLOGIES = ['triangle-list', 'triangle-strip', 'line-list', 'line-strip', 'point-list'];
const INDEX_FORMATS = ['u16', 'u32'];
// The vertex attribute formats (WebGPU's GPUVertexFormat names).
const ATTRIBUTE_FORMATS = ['float32', 'float32x2', 'float32x3', 'float32x4', 'float16x2', 'float16x4',
  'snorm16x2', 'snorm16x4', 'unorm16x2', 'unorm16x4', 'snorm8x4', 'unorm8x4', 'uint8x4',
  'uint32', 'uint32x2', 'uint32x3', 'uint32x4', 'sint32', 'sint32x2', 'sint32x3', 'sint32x4'];
const QUEUE_KINDS = ['main', 'compute', 'copy'];

function dynamicCbv(options) {
  const sizes = opt(options, 'dynamic_cbv', undefined);
  return sizes === undefined || sizes === null ? undefined : Uint32Array.from(sizes);
}

function named(table, name, what) {
  const i = table.indexOf(name);
  if (i < 0) throw new TypeError(`invalid ${what} ${JSON.stringify(name)} (expected one of ${table.join(', ')})`);
  return i;
}

function blendComponent(c = {}) {
  return [named(BLEND_FACTORS, c.src ?? 'one', 'blend factor'), named(BLEND_FACTORS, c.dst ?? 'zero', 'blend factor'),
    named(BLEND_OPS, c.op ?? 'add', 'blend op')];
}

/** Completion of queued GPU work: `done`, `wait()`, or simply `await fence`. */
/** Timestamp slots (`Device.createTimestamps`), for `CommandList.writeTimestamp` and
 * `resolveTimestamps`. */
export class Timestamps {
  constructor(handle) {
    this.handle = handle;
  }
}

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
  /** Name the resource (capture tools, validation messages, device-lost reports). */
  setLabel(label) {
    this.handle.setLabel(label);
  }
  /** What `setLabel` set, or null. */
  get label() {
    return this.handle.label ?? null;
  }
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
  /**
   * A view to bind: `{mips: [start, stop], slices: [start, stop], format, plane, array}` (all
   * optional; `array` true or false forces an array view or not), `cube: true` for a cube view
   * (6 slices per cube, sampled as a cube texture). Views cannot be copied.
   */
  view(options = {}) {
    const span = (r, what) => {
      if (r === undefined) return [0, 0];
      if (!Array.isArray(r) || r.length !== 2 || !Number.isInteger(r[0]) || !Number.isInteger(r[1]) || r[0] < 0 || r[0] >= r[1]) {
        throw new TypeError(`invalid view ${what}: expected [start, stop] integers with 0 <= start < stop`);
      }
      return [r[0], r[1] - r[0]];
    };
    const [mipStart, mipCount] = span(options.mips, 'mips');
    const [sliceStart, sliceCount] = span(options.slices, 'slices');
    const array = options.array === undefined ? 0 : options.array ? 1 : 2;
    const view = Object.create(Object.getPrototypeOf(this));
    view.device = this.device;
    view.handle = this.handle.view(Float64Array.of(mipStart, mipCount, sliceStart, sliceCount, options.format ?? 0, options.plane ?? PLANE_ALL, array, options.cube ? 1 : 0));
    view.parent = this;
    return view;
  }
  /** Size, blocks and row pitch of one mip and plane in a buffer (what `copyTo` uses). */
  planeLayout(mip = 0, plane = PLANE_ALL) {
    const [width, height, blocksWide, blocksHigh, blockSize, rowPitch, size] = this.handle.planeLayout(mip, plane);
    return { width, height, blocksWide, blocksHigh, blockSize, rowPitch, size };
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
  /** Resolve this multisampled colour texture into `destination`, an ordinary `Texture2D` of the
   * same format and size: each pixel becomes the average of its samples. */
  resolveTo(destination) {
    this.handle.resolveTo(destination.handle);
  }
  /** Queue `resolveTo`, returning a `Fence`. */
  resolveToSubmit(destination) {
    return new Fence(this.handle.resolveToSubmit(destination.handle));
  }
  async resolveToAsync(destination) {
    await this.resolveToSubmit(destination).wait();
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
  /**
   * A range view of the buffer: `{offset, size, stride, format}` (all optional; `size` 0 is to
   * the end, `stride` and `format` 0 the buffer's), bound like a buffer as CBV, SRV or UAV.
   * `offset` is a multiple of `device.minBufferViewOffsetAlignment` (256) and of the element
   * size. The view keeps the buffer alive; it cannot be copied, uploaded to or read back, and a
   * view of a view throws.
   */
  view(options = {}) {
    const view = Object.create(Object.getPrototypeOf(this));
    view.device = this.device;
    view.handle = this.handle.bufferView(Float64Array.of(options.offset ?? 0, options.size ?? 0, options.stride ?? 0, options.format ?? 0));
    view.parent = this;
    return view;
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
  const mutable = opt(options, 'mutable_format', false);
  if (typeof mutable !== 'boolean') throw new TypeError('mutable_format must be a boolean');
  self.device = options.device || getCurrentDevice();
  self.handle = self.device.handle.createTexture(dimension, width, height, depth, format, opt(options, 'slices', 1),
    opt(options, 'mips', 1), mutable, opt(options, 'samples', 1));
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
  /** Samples per pixel (1 unless created with `samples`). */
  get samples() {
    return this.handle.samples;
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
  setLabel(label) {
    this.handle.setLabel(label);
  }
  /** `new Sampler(addressU, addressV, addressW, filterMin, filterMag)` or `new Sampler({address_mode_u, ..., filter_min, filter_mag})`. */
  constructor(addressModeU = SAMPLER_ADDRESS_MODE_WRAP, addressModeV = SAMPLER_ADDRESS_MODE_WRAP,
    addressModeW = SAMPLER_ADDRESS_MODE_WRAP, filterMin = SAMPLER_FILTER_POINT, filterMag = SAMPLER_FILTER_POINT, device = undefined) {
    let more = {};
    if (isOptions(addressModeU)) {
      const o = addressModeU;
      addressModeU = opt(o, 'address_mode_u', SAMPLER_ADDRESS_MODE_WRAP);
      addressModeV = opt(o, 'address_mode_v', SAMPLER_ADDRESS_MODE_WRAP);
      addressModeW = opt(o, 'address_mode_w', SAMPLER_ADDRESS_MODE_WRAP);
      filterMin = opt(o, 'filter_min', SAMPLER_FILTER_POINT);
      filterMag = opt(o, 'filter_mag', SAMPLER_FILTER_POINT);
      device = o.device;
      more = o;
    }
    const compare = opt(more, 'compare', undefined);
    this.device = device || getCurrentDevice();
    this.handle = this.device.handle.createSampler(Float64Array.of(
      addressModeU, addressModeV, addressModeW, filterMin, filterMag,
      opt(more, 'filter_mip', SAMPLER_FILTER_POINT), opt(more, 'anisotropy', 0),
      compare === undefined ? -1 : named(COMPARE_OPS, compare, 'compare op'),
      opt(more, 'lod_min', 0), opt(more, 'lod_max', 3.4028234663852886e38), opt(more, 'border', SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK)));
  }
}

export class Compute {
  setLabel(label) {
    this.handle.setLabel(label);
  }
  /**
   * `new Compute(shader, {cbv, srv, uav, samplers, push_size, bindless, max_bindless, dynamic_cbv, device})`.
   * `dynamic_cbv` (or `dynamicCbv`): window sizes in bytes of dynamic constant buffers, CBV slots
   * `0..dynamic_cbv.length`, read at the offsets `CommandList.setDynamicOffsets` sets (one-shot
   * dispatches read offset 0).
   */
  constructor(shader, options = {}) {
    this.device = options.device || getCurrentDevice();
    const bindings = new native.Bindings();
    for (const r of opt(options, 'cbv', [])) bindings.cbv(r.handle);
    for (const r of opt(options, 'srv', [])) bindings.srv(r.handle);
    for (const r of opt(options, 'uav', [])) bindings.uav(r.handle);
    for (const s of opt(options, 'samplers', [])) bindings.sampler(s.handle);
    const bindless = opt(options, 'bindless', false) ? opt(options, 'max_bindless', 64) : 0;
    try {
      this.handle = this.device.handle.createCompute(shader.handle, bindings, opt(options, 'push_size', 0), bindless, dynamicCbv(options));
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
  /**
   * Queue a dispatch whose group counts are 3 uint32 read from `indirectBuffer` at `offset`.
   * Throws for an offset that is not a multiple of 4, a readback buffer, or an `offset + 12`
   * past the buffer (stricter since 2026-12).
   */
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
  setLabel(label) {
    this.handle.setLabel(label);
  }
  /**
   * `new Rasterizer(vs, ps, {rtv, dsv, cbv, srv, uav, samplers, push_size, wireframe, ccw, device})`:
   * a vertex and a pixel shader drawing into `rtv` (2D textures of the same size) and an optional `dsv` (a `D32_FLOAT` texture).
   * By default it draws triangle lists, tests depth less with depth writes, and culls back faces,
   * clockwise being front unless `ccw`; clip space is y-up.
   *
   * Raster state: `rtvFormats` / `dsvFormat` (pipelines for render passes of a `CommandList` need no
   * textures), `blend` (one `{color, alpha, writeMask}` per target), `depth` (`{compare, write, bias}`),
   * `cull` (`'none' | 'front' | 'back'`) and `topology` (`'triangle-list'`, `'triangle-strip'`, `'line-list'`,
   * `'line-strip'`, `'point-list'`).
   *
   * Vertex buffers: `vertexBuffers`, one layout per slot, `{stride, perInstance, attributes}` with
   * attributes `{location, format, offset}` (`location` is the vertex shader's `@location`, `format`
   * a GPUVertexFormat name such as `'float32x3'` or `'unorm8x4'`). The buffers are set in a render
   * pass with `CommandList.setVertexBuffer(slot, buffer, offset)`: such a pipeline draws in render
   * passes only. Without them vertex shaders read their data by vertex/instance index.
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
      for (const f of opt(options, 'rtv_formats', [])) bindings.rtvFormat(f);
      const dsvFormat = opt(options, 'dsv_format', undefined);
      if (dsvFormat !== undefined && dsvFormat !== null) bindings.dsvFormat(dsvFormat);
      for (const b of opt(options, 'blend', [])) {
        const mask = b.writeMask ?? b.write_mask ?? 15;
        if (!Number.isInteger(mask) || mask < 0 || mask > 15) throw new RangeError('blend writeMask must be an integer from 0 to 15');
        bindings.blend(...blendComponent(b.color), ...blendComponent(b.alpha), mask);
      }
      const depth = opt(options, 'depth', undefined);
      if (depth) {
        const bias = depth.bias ?? {};
        bindings.depth(named(COMPARE_OPS, depth.compare ?? 'less', 'compare op'), depth.write ?? true,
          bias.constant ?? 0, bias.slope ?? 0, bias.clamp ?? 0);
      }
      const cull = opt(options, 'cull', undefined);
      if (cull !== undefined) bindings.cull(named(CULL_MODES, cull, 'cull mode'));
      const topology = opt(options, 'topology', undefined);
      if (topology !== undefined) bindings.topology(named(TOPOLOGIES, topology, 'topology'));
      for (const layout of opt(options, 'vertex_buffers', [])) {
        const attributes = (layout.attributes ?? []).flatMap((a) => [a.location,
          named(ATTRIBUTE_FORMATS, a.format, 'attribute format'), a.offset ?? 0]);
        bindings.vertexBuffer(layout.stride, !!(layout.perInstance ?? layout.per_instance), Uint32Array.from(attributes));
      }
      this.handle = this.device.handle.createRasterizer(
        vs.handle,
        ps.handle,
        bindings,
        opt(options, 'push_size', 0),
        !!opt(options, 'wireframe', false),
        !!opt(options, 'ccw', false),
        dynamicCbv(options),
        opt(options, 'samples', 0),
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
  /**
   * Queue an indexed draw of `indices` indices from `indexBuffer`; options `{instances = 1, firstIndex,
   * baseVertex, firstInstance, push, offset (bytes into the buffer), format ('u16' | 'u32', default 'u32')}`.
   */
  drawIndexed(indexBuffer, indices, options = {}) {
    this.handle.drawIndexed(indexBuffer.handle, ...indexedArgs(indices, options));
  }
  drawIndexedSubmit(indexBuffer, indices, options = {}) {
    return new Fence(this.handle.drawIndexedSubmit(indexBuffer.handle, ...indexedArgs(indices, options)));
  }
  async drawIndexedAsync(indexBuffer, indices, options = {}) {
    await this.drawIndexedSubmit(indexBuffer, indices, options).wait();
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

// offset, format, indices, instances, firstIndex, baseVertex, firstInstance, push (of `Rasterizer.drawIndexed`)
function indexedArgs(indices, o) {
  return [o.offset ?? 0, named(INDEX_FORMATS, o.format ?? 'u32', 'index format'), indices, o.instances ?? 1,
    o.firstIndex ?? 0, o.baseVertex ?? 0, o.firstInstance ?? 0, bytes(o.push)];
}

function loadOp(load, what) {
  if (load === 'load') return [0, undefined];
  if (load === 'dont-care') return [2, undefined];
  const depth = what === 'depth target';
  if (depth) {
    if (typeof load === 'number' && Number.isFinite(load)) return [1, load];
  } else if ((Array.isArray(load) || ArrayBuffer.isView(load)) && load.length === 4
    && Array.from(load).every((v) => typeof v === 'number' && Number.isFinite(v))) {
    return [1, load];
  }
  throw new TypeError(`invalid load of a ${what}: expected 'load', 'dont-care' or a clear value (${depth ? 'a finite number' : 'an array of 4 finite numbers'})`);
}

// The stencil of a depth target: [load op, clear value]. Depth targets default to DontCare.
function stencilOp(stencil) {
  if (stencil === undefined || stencil === 'dont-care') return [2, 0];
  if (stencil === 'load') return [0, 0];
  if (typeof stencil === 'number' && Number.isInteger(stencil) && stencil >= 0 && stencil <= 255) return [1, stencil];
  throw new TypeError("invalid stencil of a depth target: expected 'load', 'dont-care' or an integer from 0 to 255");
}

/**
 * Many operations recorded, then submitted as one unit with `submit()`; compushady inserts the
 * barriers between them from what each one binds. Each command uses the resources its pipeline is
 * bound to when it is recorded (a later `bindUav` only affects later commands). The list cannot
 * be used after `submit`. There is no ray tracing on WebGPU, so no `buildTlas`, `dispatchRays` or
 * `dispatchRaysIndirect`.
 *
 * `new CommandList({ reusable: true })` makes a list that `finish()` closes for reuse: the
 * returned `RecordedList` is submitted as often as needed.
 *
 * `kind` (`'main'`, the default, `'compute'` or `'copy'`) picks the queue the list runs on:
 * `submit()` sends it there. Compute lists record dispatches, copies, timestamps and barriers;
 * copy lists record copies and barriers. What a kind cannot record throws, and the list stays
 * usable. WebGPU has one queue, which the compute and copy queues alias.
 */
export class CommandList {
  /** `options`: a `Device`, or `{ device, reusable, kind }`. */
  constructor(options = undefined) {
    const { device, reusable = false, kind = 'main' } = options instanceof Device ? { device: options } : (options || {});
    this.device = device || getCurrentDevice();
    this.kind = kind;
    const k = named(QUEUE_KINDS, kind, 'queue kind');
    this.handle = reusable ? this.device.handle.createReusableCommandList(k) : this.device.handle.createCommandList(k);
  }
  dispatch(compute, x, y, z, push = undefined) {
    this.handle.dispatch(compute.handle, x, y, z, bytes(push));
  }
  /** `compute.dispatchIndirect` in the list, with the same checks (stricter since 2026-12). */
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
  /**
   * Open a render pass: `{color: [{view, load, store = true}], depth: {view, load, store = true}}`,
   * where `load` is `'load'`, `'dont-care'`, or a clear value (`[r, g, b, a]` / a depth number); the depth
   * target also takes `stencil: 'load' | 'dont-care' | 0..255` (default `'dont-care'`). Draw
   * with `draw` / `drawIndexed` / `drawIndirect` / `drawIndexedIndirect` of rasterizers made for the
   * targets' formats, then `endRender()`.
   */
  beginRender(desc) {
    const targets = new native.RenderTargets();
    try {
      for (const c of desc.color ?? []) {
        const [op, value] = loadOp(c.load, 'colour target');
        targets.color(c.view.handle, op, new Float32Array(op === 1 ? value : []), c.store ?? true);
      }
      if (desc.depth) {
        const [op, value] = loadOp(desc.depth.load, 'depth target');
        const [sop, svalue] = stencilOp(desc.depth.stencil);
        targets.depth(desc.depth.view.handle, op, op === 1 ? value : 0, desc.depth.store ?? true, sop, svalue);
      }
      this.handle.beginRender(targets);
    } finally {
      targets.free();
    }
  }
  endRender() {
    this.handle.endRender();
  }
  /**
   * The byte offsets (multiples of 256, at most 8) of the dynamic constant buffers of the
   * following operations, one per `dynamicCbv` slot of their pipelines, until the next call.
   * Inside a render pass each draw keeps the offsets set when it is recorded. There are no heap
   * access declarations (`heap_accesses` in Python) here: WebGPU has no descriptor heaps or
   * bindless pipelines.
   */
  setDynamicOffsets(offsets) {
    this.handle.setDynamicOffsets(Uint32Array.from(offsets));
  }
  /** Viewport in pixels (default depth range 0 to 1) of the open pass. */
  setViewport(x, y, width, height, minDepth = 0, maxDepth = 1) {
    this.handle.setViewport(x, y, width, height, minDepth, maxDepth);
  }
  setScissor(x, y, width, height) {
    this.handle.setScissor(x, y, width, height);
  }
  /** The colour of the `'constant'` blend factors. */
  setBlendConstant(color) {
    if (!(Array.isArray(color) || ArrayBuffer.isView(color)) || color.length !== 4
      || !Array.from(color).every((v) => typeof v === 'number' && Number.isFinite(v))) {
      throw new TypeError('invalid blend constant: expected an array of 4 finite numbers');
    }
    this.handle.setBlendConstant(new Float32Array(color));
  }
  /** The index buffer of the following indexed draws of the pass (`offset` in bytes). */
  setIndexBuffer(buffer, offset = 0, format = 'u32') {
    this.handle.setIndexBuffer(buffer.handle, offset, named(INDEX_FORMATS, format, 'index format'));
  }
  /**
   * The buffer of vertex buffer slot `slot` (a layout of the rasterizer's `vertexBuffers`) for the
   * following draws of the pass, from `offset` bytes.
   */
  setVertexBuffer(slot, buffer, offset = 0) {
    this.handle.setVertexBuffer(slot, buffer.handle, offset);
  }
  /** Draw `indices` indices of the index buffer set with `setIndexBuffer`. */
  drawIndexed(rasterizer, indices, instances = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0, push = undefined) {
    this.handle.drawIndexed(rasterizer.handle, indices, instances, firstIndex, baseVertex, firstInstance, bytes(push));
  }
  /** Indexed draws from 20 byte arguments in `args` (there are no draw counts on WebGPU: `drawCount` draws are issued). */
  drawIndexedIndirect(rasterizer, args, offset = 0, drawCount = 1, stride = 20, push = undefined) {
    this.handle.drawIndexedIndirect(rasterizer.handle, args.handle, offset, drawCount, stride, bytes(push));
  }
  /** `Resource.resolveTo`, recorded: outside render passes. */
  resolve(source, destination) {
    this.handle.resolve(source.handle, destination.handle);
  }
  /** GPU copy; `region` as in `Resource.copyTo`. */
  copy(source, destination, region_ = {}) {
    this.handle.copy(source.handle, destination.handle, region(region_));
  }
  /** Make the next use of each resource wait for everything recorded before it. */
  barrier(...resources) {
    for (const r of resources) this.handle.barrier(r.handle);
  }
  /** Record a timestamp in slot `index` of `queries` (not inside a render pass). */
  writeTimestamp(queries, index) {
    this.handle.writeTimestamp(queries.handle, index);
  }
  /** Write slots `start` up to, not including, `stop` of `queries` as u64 ticks into `buffer` at
   * `offset` (a multiple of 8). */
  resolveTimestamps(queries, [start, stop], buffer, offset = 0) {
    this.handle.resolveTimestamps(queries.handle, start, stop, buffer.handle, offset);
  }
  /** Open a named debug group (capture tools, device-lost reports); close it with `popGroup`. */
  pushGroup(name) {
    this.handle.pushGroup(name);
  }
  popGroup() {
    this.handle.popGroup();
  }
  /** A named point in the list. */
  marker(name) {
    this.handle.marker(name);
  }
  setLabel(label) {
    this.handle.setLabel(label);
  }
  /** Submit the list to the queue of its kind; resolves when its work is done. The list cannot
   * be used afterwards. */
  async submit() {
    await new Fence(this.handle.submit()).wait();
  }
  /** Close a `reusable` list for reuse: returns a `RecordedList`. Throws for a list that is not
   * reusable, or with a render pass or a debug group open. The list cannot be used afterwards,
   * whether this succeeds or not. */
  finish() {
    return new RecordedList(this.device, this.handle.finish());
  }
}

/**
 * A list recorded once (`new CommandList({ reusable: true })`, then `finish()`) and submitted as
 * often as needed. Each submission runs the commands as recorded: push constants, copy regions and
 * the pipelines' bindings are those of the recording; what changes between submissions goes
 * through the contents of buffers and textures. WebGPU command buffers run once, so each submission records
 * the list again from its log: the saving is the application's own recording.
 */
export class RecordedList {
  constructor(device, handle) {
    this.device = device;
    this.handle = handle;
  }
  /** Submit the list once more; resolves when this submission's work is done. The submission is
   * queued before this returns, so several can be in flight. */
  async submit() {
    await new Fence(this.handle.submit()).wait();
  }
}

/**
 * One of the device's queues (`Device.queue`). `CommandList.submit()` already submits a list to
 * the queue of its kind; this is the explicit form. WebGPU has one queue: every kind aliases it,
 * with the same calls and results.
 */
export class Queue {
  constructor(device, handle) {
    this.device = device;
    this.handle = handle;
  }
  /** `'main'`, `'compute'` or `'copy'`. */
  get kind() {
    return QUEUE_KINDS[this.handle.kind];
  }
  /** Submit a `CommandList` made for this queue's kind (throws otherwise; the list cannot be
   * used afterwards either way). Returns its `Fence` (await it for completion). */
  submit(list) {
    return new Fence(this.handle.submit(list.handle));
  }
  /** Submit a `RecordedList` made for this queue's kind (throws otherwise, and it stays usable).
   * Returns this submission's `Fence`. */
  submitRecorded(recorded) {
    return new Fence(this.handle.submitRecorded(recorded.handle));
  }
  /** Make later submissions on this queue wait for `fence`, which may come from another queue
   * (nothing to do in browsers, where every queue is the same one). */
  wait(fence) {
    this.handle.wait(fence.handle);
  }
  /** Nanoseconds per tick of timestamps written on this queue (0 where it cannot write them). */
  get timestampPeriodNs() {
    return this.handle.timestampPeriodNs;
  }
}

export class Swapchain {
  /**
   * Present to a `<canvas>` (or `OffscreenCanvas`); its current width/height is the swapchain size.
   * `colorSpace` is "srgb": WebGPU canvases are SDR here.
   */
  constructor(canvas, format = formats.B8G8R8A8_UNORM, numBuffers = 3, device = undefined, colorSpace = "srgb") {
    if (colorSpace !== "srgb") {
      throw new Error(`the ${colorSpace} colour space is not supported in the browser (only "srgb")`);
    }
    this.colorSpace = colorSpace;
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

// `compile(source, entryPoint, target, device)` as in Python's `compushady.shaders.<language>.compile`
// (`target` is checked by `checkTarget`, then ignored); a `Device` in place of `target` still works.
function compiler(method, checkTarget) {
  return {
    compile(source, entryPoint = 'main', target = undefined, device = undefined) {
      if (target instanceof Device) {
        [target, device] = [undefined, target];
      }
      checkTarget(target);
      const d = device || getCurrentDevice();
      return new Shader(d.handle[method](source, entryPoint));
    },
  };
}

/** `wgsl.compile(source, entryPoint = 'main', target)`: `target` is ignored, WGSL entry points declare their stage. */
export const wgsl = compiler('compileWgsl', () => {});
/** `glsl.compile(source, entryPoint = 'main', target = 'cs_6_0')` (compute shaders, `cs_*` targets). */
export const glsl = compiler('compileGlsl', (target) => {
  if (target !== undefined && target !== null && !String(target).startsWith('cs_')) {
    throw new Error(`GLSL shaders can only be compute shaders (target cs_*), got ${target}`);
  }
});
/** `spirv.load(bytes)`: precompiled SPIR-V following compushady's binding model. */
export const spirv = {
  load(code) {
    return new Shader(native.Shader.fromSpirv(bytes(code)));
  },
};

export const shaders = { wgsl, glsl, spirv };
