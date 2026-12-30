// Browser tests of the compushady npm package (open test/index.html through a web server).
import * as cs from '../compushady.js';
import * as shaders from '../shaders/index.js';
import * as wgslModule from '../shaders/wgsl.js';
import { addConformanceTest, addSuiteTest, addModelTests, addTests } from './onnx_tests.js';

const tests = [];
// `test(name, fn)`, or `test(name, STORAGE, fn)` for tests that need compute or storage buffers
// (skipped on WebGL2).
const test = (name, a, b) => tests.push(b ? { name, fn: b, ...a } : { name, fn: a });
const STORAGE = { storage: true };

function assert(cond, message = 'assertion failed') {
  if (!cond) throw new Error(message);
}

function assertEqual(a, b, message = '') {
  const ja = JSON.stringify(Array.from(a));
  const jb = JSON.stringify(Array.from(b));
  if (ja !== jb) throw new Error(`${message} expected ${jb}, got ${ja}`);
}

async function assertRejects(fn, pattern) {
  try {
    await fn();
  } catch (e) {
    if (pattern && !pattern.test(String(e.message || e))) throw new Error(`unexpected error: ${e.message || e}`);
    return;
  }
  throw new Error('expected an error');
}

/** Calls `fn(live)`, where `live()` is how many of the GPUBuffers made since are not destroyed. */
async function countBuffers(fn) {
  const { createBuffer } = GPUDevice.prototype;
  const { destroy } = GPUBuffer.prototype;
  const live = new Set();
  GPUDevice.prototype.createBuffer = function (...args) {
    const buffer = createBuffer.apply(this, args);
    live.add(buffer);
    return buffer;
  };
  GPUBuffer.prototype.destroy = function () {
    live.delete(this);
    return destroy.call(this);
  };
  try {
    await fn(() => live.size);
  } finally {
    GPUDevice.prototype.createBuffer = createBuffer;
    GPUBuffer.prototype.destroy = destroy;
  }
}

const u32 = (bytes) => new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const f32 = (bytes) => new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);

test('device', async () => {
  const device = cs.getCurrentDevice();
  assert(device.name.length > 0, 'device name');
  assert(device.backend === (backend || 'webgpu'), `backend ${device.backend}`);
  assert(device.compute === (device.backend === 'webgpu'), `compute ${device.compute}`);
});

test('upload/copy/readback', async () => {
  const up = new cs.Buffer(8, cs.HEAP_UPLOAD);
  const rb = new cs.Buffer(8, cs.HEAP_READBACK);
  up.upload('hello!!!');
  up.copyTo(rb);
  assert(new TextDecoder().decode(await rb.readback()) === 'hello!!!');
  assertEqual(await rb.readback(2, 1), [101, 108], 'partial readback');
});

test('upload buffer readback (no GPU)', async () => {
  const up = new cs.Buffer(4, cs.HEAP_UPLOAD);
  up.upload(new Uint8Array([1, 2, 3, 4]));
  assertEqual(await up.readback(), [1, 2, 3, 4]);
});

test('wgsl compute fill', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = id.x * 2u; }`);
  const b = new cs.Buffer(16, { stride: 4 });
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  const compute = new cs.Compute(shader, { uav: [b] });
  compute.dispatch(4, 1, 1);
  b.copyTo(rb);
  assertEqual(u32(await rb.readback()), [0, 2, 4, 6]);
});

test('compushady/shaders modules (as Python compushady.shaders)', STORAGE, async () => {
  const source = `
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = id.x + 7u; }`;
  assert(shaders.wgsl.compile === wgslModule.compile && shaders.wgsl.compile === cs.wgsl.compile, 'one compiler');
  const shader = shaders.wgsl.compile(source, 'main', 'cs_6_0');
  assert(shader instanceof shaders.ShaderBlob, 'ShaderBlob');
  assert(cs.wgsl.compile(source, 'main', cs.getCurrentDevice()) instanceof cs.Shader, 'device third');
  assert(cs.wgsl.compile(source, 'main', null, cs.getCurrentDevice()) instanceof cs.Shader, 'device fourth');
  assert(typeof shaders.spirv.load === 'function', 'spirv.load');
  await assertRejects(() => shaders.glsl.compile('#version 450\nvoid main() {}', 'main', 'vs_6_0'), /cs_\*/);
  const b = new cs.Buffer(8, { stride: 4 });
  const rb = new cs.Buffer(8, cs.HEAP_READBACK);
  new cs.Compute(shader, { uav: [b] }).dispatch(2, 1, 1);
  b.copyTo(rb);
  assertEqual(u32(await rb.readback()), [7, 8]);
});

test('glsl compute fill', STORAGE, async () => {
  const shader = cs.glsl.compile(`#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { uint data[]; };
void main() { data[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x + 100u; }`);
  const b = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  new cs.Compute(shader, { uav: [b] }).dispatch(4, 1, 1);
  b.copyTo(rb);
  assertEqual(u32(await rb.readback()), [100, 101, 102, 103]);
});

test('cbv + srv + uav', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
struct Config { add: u32, mul: u32 }
@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { output[id.x] = input[id.x] * config.mul + config.add; }`);
  const up = new cs.Buffer(32, cs.HEAP_UPLOAD);
  const config = new cs.Buffer(16);
  const input = new cs.Buffer(16);
  const output = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  up.upload(new Uint32Array([5, 10, 0, 0, 1, 2, 3, 4]));
  up.copyTo(config, { size: 16 });
  up.copyTo(input, { size: 16, src_offset: 16 });
  new cs.Compute(shader, { cbv: [config], srv: [input], uav: [output] }).dispatch(1, 1, 1);
  output.copyTo(rb);
  assertEqual(u32(await rb.readback()), [15, 25, 35, 45]);
});

test('texture2d write + readback2d', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  textureStore(dst, id.xy, vec4<f32>(f32(id.x) / 255.0, f32(id.y) / 255.0, 1.0, 1.0));
}`);
  const t = new cs.Texture2D(3, 2, cs.R8G8B8A8_UNORM);
  const rb = new cs.Buffer(t.size, cs.HEAP_READBACK);
  new cs.Compute(shader, { uav: [t] }).dispatch(3, 2, 1);
  t.copyTo(rb);
  const pixels = await rb.readback2d(t.rowPitch, t.width, t.height, 4);
  assertEqual(pixels, [0, 0, 255, 255, 1, 0, 255, 255, 2, 0, 255, 255, 0, 1, 255, 255, 1, 1, 255, 255, 2, 1, 255, 255]);
});

test('texture upload + sampler', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main() { output[0] = textureSampleLevel(source, smp, vec2<f32>(0.5, 0.5), 0.0); }`);
  const t = new cs.Texture2D(2, 2, cs.R32G32B32A32_FLOAT);
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  const px = new Float32Array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]);
  up.upload2d(px, t.rowPitch, 2, 2, 16);
  up.copyTo(t);
  const out = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  const sampler = new cs.Sampler({ filter_min: cs.SAMPLER_FILTER_POINT, filter_mag: cs.SAMPLER_FILTER_POINT });
  new cs.Compute(shader, { srv: [t], uav: [out], samplers: [sampler] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  // Point sampling at the center picks texel (1, 1).
  assertEqual(f32(await rb.readback()), [2, 2, 2, 2]);
});

test('texture3d and texture1d round trip', async () => {
  for (const t of [new cs.Texture3D(4, 2, 2, cs.R8_UNORM), new cs.Texture1D(8, cs.R32_UINT)]) {
    const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
    const rb = new cs.Buffer(t.size, cs.HEAP_READBACK);
    // Rows are rowPitch (256) bytes apart: only the texels of each row round trip.
    const row = t.width * (t instanceof cs.Texture3D ? 1 : 4);
    const rows = t.size / t.rowPitch;
    const data = Uint8Array.from({ length: t.size }, (_, i) => (i % t.rowPitch < row ? (i * 7) & 0xff : 0));
    up.upload(data);
    up.copyTo(t);
    t.copyTo(rb);
    assert(rows === (t instanceof cs.Texture3D ? 4 : 1), `rows ${rows}`);
    assertEqual(await rb.readback(), data, t.constructor.name);
  }
});

test('async: submit fences and await', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] += 1u; }`);
  const b = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  const compute = new cs.Compute(shader, { uav: [b] });
  const fences = [];
  for (let i = 0; i < 32; i++) fences.push(compute.dispatchSubmit(4, 1, 1));
  await Promise.all([compute.dispatchAsync(4, 1, 1), compute.dispatchAsync(4, 1, 1)]);
  const copy = b.copyToSubmit(rb);
  await copy;
  assert(copy.done, 'copy fence done');
  assert(fences.every((f) => f.done), 'earlier fences done');
  assertEqual(u32(await rb.readback()), [34, 34, 34, 34]);
});

test('dispatch indirect', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = 7u; }`);
  const args = new cs.Buffer(12);
  const up = new cs.Buffer(12, cs.HEAP_UPLOAD);
  up.upload(new Uint32Array([3, 1, 1]));
  up.copyTo(args);
  const b = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  await new cs.Compute(shader, { uav: [b] }).dispatchIndirectAsync(args);
  b.copyTo(rb);
  assertEqual(u32(await rb.readback()), [7, 7, 7, 0]);
});

test('rebind uav', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main() { data[0] = 42u; }`);
  const a = new cs.Buffer(4);
  const b = new cs.Buffer(4);
  const rb = new cs.Buffer(4, cs.HEAP_READBACK);
  const compute = new cs.Compute(shader, { uav: [a] });
  compute.bindUav(0, b);
  compute.dispatch(1, 1, 1);
  b.copyTo(rb);
  assertEqual(u32(await rb.readback()), [42]);
});

const DOUBLE_WGSL = `
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { output[id.x] = input[id.x] * 2u + 1u; }`;

const INCREMENT_WGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = data[id.x] + 1u; }`;

function gpuU32(values) {
  const up = new cs.Buffer(values.length * 4, cs.HEAP_UPLOAD);
  up.upload(new Uint32Array(values));
  const gpu = new cs.Buffer(values.length * 4, { stride: 4 });
  up.copyTo(gpu);
  return gpu;
}

async function readU32(buffer) {
  const rb = new cs.Buffer(buffer.size, cs.HEAP_READBACK);
  buffer.copyTo(rb);
  return Array.from(u32(await rb.readback()));
}

test('command list: read after write', STORAGE, async () => {
  const a = gpuU32(Array.from({ length: 64 }, (_, i) => i));
  const b = gpuU32(new Array(64).fill(0));
  const c = gpuU32(new Array(64).fill(0));
  const shader = cs.wgsl.compile(DOUBLE_WGSL);
  const first = new cs.Compute(shader, { srv: [a], uav: [b] });
  const second = new cs.Compute(shader, { srv: [b], uav: [c] });
  const list = cs.getCurrentDevice().createCommandList();
  list.dispatch(first, 1, 1, 1);
  list.dispatch(second, 1, 1, 1);
  await list.submit();
  assertEqual(await readU32(c), Array.from({ length: 64 }, (_, i) => (i * 2 + 1) * 2 + 1));
});

test('command list: uav after uav', STORAGE, async () => {
  const buf = gpuU32(new Array(64).fill(0));
  const inc = new cs.Compute(cs.wgsl.compile(INCREMENT_WGSL), { uav: [buf] });
  const list = new cs.CommandList();
  for (let i = 0; i < 10; i++) list.dispatch(inc, 1, 1, 1);
  await list.submit();
  assertEqual(await readU32(buf), new Array(64).fill(10));
});

test('command list: copy, then a one-shot dispatch and readback', STORAGE, async () => {
  const up = new cs.Buffer(256, cs.HEAP_UPLOAD);
  up.upload(new Uint32Array(Array.from({ length: 64 }, (_, i) => i)));
  const gpu = new cs.Buffer(256, { stride: 4 });
  const rb = new cs.Buffer(256, cs.HEAP_READBACK);
  const list = new cs.CommandList();
  list.copy(up, gpu);
  list.barrier(gpu);
  list.copy(gpu, rb);
  await list.submit();
  assertEqual(u32(await rb.readback()), Array.from({ length: 64 }, (_, i) => i));
  await assertRejects(() => list.submit(), /already submitted/);
  // A one-shot call (its own list inside) followed by a readback: the browser fence path.
  const buf = gpuU32(new Array(64).fill(5));
  const inc = new cs.Compute(cs.wgsl.compile(INCREMENT_WGSL), { uav: [buf] });
  inc.dispatch(1, 1, 1);
  const out = new cs.Buffer(256, cs.HEAP_READBACK);
  await buf.copyToAsync(out);
  assertEqual(u32(await out.readback()), new Array(64).fill(6));
});

test('errors', async () => {
  await assertRejects(() => cs.wgsl.compile('fn main( {'), /expected|error/i);
  const rb = new cs.Buffer(4, cs.HEAP_READBACK);
  await assertRejects(() => rb.readback(8), /out of bounds/);
  await assertRejects(() => new cs.Buffer(0), /zero size/);
  const b = new cs.Buffer(4);
  await assertRejects(() => b.readback(), /CPU visible/);
});

const RASTER = `
struct Params { color: vec4<f32>, z: f32, ccw: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> params: Params;

// A triangle pointing up (clockwise), or full screen at depth params.z (wound by params.ccw).
@vertex
fn up(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(0.0, 0.6), vec2<f32>(0.6, -0.6), vec2<f32>(-0.6, -0.6));
    return vec4<f32>(p[id], 0.0, 1.0);
}

@vertex
fn full(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(-1.0, 3.0), vec2<f32>(3.0, -1.0));
    let i = select(id, (3u - id) % 3u, params.ccw != 0u);
    return vec4<f32>(p[i], params.z, 1.0);
}

struct Targets { @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }

@fragment
fn one() -> @location(0) vec4<f32> { return params.color; }

@fragment
fn two() -> Targets { return Targets(params.color, vec4<f32>(1.0) - params.color); }`;

function rasterParams(color, z = 0, ccw = false) {
  const b = new cs.Buffer(256, cs.HEAP_UPLOAD);
  const data = new ArrayBuffer(32);
  new Float32Array(data, 0, 5).set([...color, z]);
  new Uint32Array(data, 20, 1)[0] = ccw ? 1 : 0;
  b.upload(new Uint8Array(data));
  return b;
}

async function pixel(texture, x, y) {
  const rb = new cs.Buffer(texture.size, cs.HEAP_READBACK);
  texture.copyTo(rb);
  const all = await rb.readback2d(texture.rowPitch, texture.width, texture.height, 4);
  return Array.from(all.slice((y * texture.width + x) * 4, (y * texture.width + x) * 4 + 4));
}

test('rasterizer: orientation and uniform', async () => {
  const t = new cs.Texture2D(64, 64, cs.R8G8B8A8_UNORM);
  const r = new cs.Rasterizer(cs.wgsl.compile(RASTER, 'up'), cs.wgsl.compile(RASTER, 'one'), { rtv: [t], cbv: [rasterParams([0, 1, 0, 1])] });
  r.clear([0, 0, 0, 1]);
  r.draw(3);
  assertEqual(await pixel(t, 32, 32), [0, 255, 0, 255], 'centre');
  assertEqual(await pixel(t, 20, 45), [0, 255, 0, 255], 'base (bottom)');
  assertEqual(await pixel(t, 20, 19), [0, 0, 0, 255], 'beside the apex (top)');
});

test('rasterizer: depth, winding, two targets', async () => {
  const a = new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM);
  const b = new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM);
  const depth = new cs.Texture2D(16, 16, cs.D32_FLOAT);
  const vs = cs.wgsl.compile(RASTER, 'full');
  const ps = cs.wgsl.compile(RASTER, 'two');
  const draw = (r, color, z, ccw = false) => {
    r.bindCbv(0, rasterParams(color, z, ccw));
    r.draw(3);
  };
  const r = new cs.Rasterizer(vs, ps, { rtv: [a, b], dsv: depth, cbv: [rasterParams([0, 0, 0, 0])] });
  r.clear([0, 0, 0, 0]);
  draw(r, [1, 0, 0, 1], 0.5);
  assertEqual(await pixel(a, 8, 8), [255, 0, 0, 255], 'first draw');
  assertEqual(await pixel(b, 8, 8), [0, 255, 255, 0], 'second target');
  draw(r, [0, 1, 0, 1], 0.7);
  assertEqual(await pixel(a, 8, 8), [255, 0, 0, 255], 'behind: depth test');
  draw(r, [0, 0, 1, 1], 0.3);
  assertEqual(await pixel(a, 8, 8), [0, 0, 255, 255], 'in front');
  draw(r, [1, 1, 1, 1], 0.1, true);
  assertEqual(await pixel(a, 8, 8), [0, 0, 255, 255], 'counter-clockwise: culled');
  const ccw = new cs.Rasterizer(vs, ps, { rtv: [a, b], cbv: [rasterParams([0, 0, 0, 0])], ccw: true });
  draw(ccw, [1, 1, 1, 1], 0.1, true);
  assertEqual(await pixel(a, 8, 8), [255, 255, 255, 255], 'ccw: true draws it');
});

// Render passes of command lists. Vertices come from verts by vertex_index; each instance moves right
// by dx, each draw right by shift and forward by dz (no push constants on WebGPU: every draw rebinds
// its own uniform buffer).
const PASS_WGSL = `
struct Params { color: vec4<f32>, color1: vec4<f32>, dx: f32, dz: f32, shift: f32, pad: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;

@vertex
fn vs(@builtin(vertex_index) id: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
    let v = verts[id];
    return vec4<f32>(v.x + f32(inst) * params.dx + params.shift, v.y, v.z + params.dz, 1.0);
}

@fragment
fn ps() -> @location(0) vec4<f32> { return params.color; }`;

// Left triangle, clockwise: covers pixel (2, 8) of a 16x16 target, not (13, 8).
const TRI_L = [[-1, -1, 0, 1], [-1, 1, 0, 1], [-0.1, 0, 0, 1]];
// Right triangle (the mirror of L): covers pixel (13, 8).
const TRI_R = [[0.1, 0, 0, 1], [1, 1, 0, 1], [1, -1, 0, 1]];
const TRI_FULL = [[-1, -1, 0, 1], [-1, 3, 0, 1], [3, -1, 0, 1]];
// Moves the left triangle onto the right half: a shift, or a dx per instance.
const RIGHT = 1.1;
const RED = [1, 0, 0, 1];
const GREEN = [0, 1, 0, 1];
const BLUE = [0, 0, 1, 1];
const BLACK = [0, 0, 0, 0];
const ON_RED = [255, 0, 0, 255];
const OFF = [0, 0, 0, 0];

function uniform(color, { color1 = BLACK, dx = 0, dz = 0, shift = 0 } = {}) {
  const b = new cs.Buffer(256, cs.HEAP_UPLOAD);
  b.upload(new Float32Array([...color, ...color1, dx, dz, shift, 0]));
  return b;
}

function gpuBytes(data, stride) {
  const up = new cs.Buffer(data.byteLength, cs.HEAP_UPLOAD);
  up.upload(data);
  const gpu = new cs.Buffer(data.byteLength, { stride });
  up.copyTo(gpu);
  return gpu;
}

const verts = (v) => gpuBytes(new Float32Array(v.flat()), 16);
const u32s = (values) => gpuBytes(new Uint32Array(values), 4);
const u16s = (values) => gpuBytes(new Uint16Array(values), 2);
const target = (format = cs.R8G8B8A8_UNORM) => new cs.Texture2D(16, 16, format);

// A pipeline for render passes (formats, no textures) that draws `v`.
function passRaster(v, options = {}) {
  return new cs.Rasterizer(cs.wgsl.compile(PASS_WGSL, 'vs'), cs.wgsl.compile(PASS_WGSL, 'ps'),
    { rtvFormats: [cs.R8G8B8A8_UNORM], cbv: [uniform(BLACK)], srv: [v], ...options });
}

// Draws without storage buffers (WebGL2 has none): vertices from a constant array, the left
// triangle (TRI_L) then the right one (TRI_R).
const PLAIN_WGSL = `
struct Params { color: vec4<f32>, shift: f32, pad0: f32, pad1: f32, pad2: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;

@vertex
fn vs(@builtin(vertex_index) id: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-0.1, 0.0),
                                vec2<f32>(0.1, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, -1.0));
    return vec4<f32>(p[id].x + f32(inst) * params.shift, p[id].y, 0.0, 1.0);
}

@fragment
fn color() -> @location(0) vec4<f32> { return params.color; }

@fragment
fn sampled(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureSampleLevel(tex, smp, pos.xy / 16.0, 0.0);
}`;

function plainParams(color, shift = 0) {
  const b = new cs.Buffer(256, cs.HEAP_UPLOAD);
  b.upload(new Float32Array([...color, shift, 0, 0, 0]));
  return b;
}

test('plain draws: indices, instances, index offset', async () => {
  const r = new cs.Rasterizer(cs.wgsl.compile(PLAIN_WGSL, 'vs'), cs.wgsl.compile(PLAIN_WGSL, 'color'),
    { rtvFormats: [cs.R8G8B8A8_UNORM], cbv: [plainParams(RED)] });
  const ib32 = u32s([0, 1, 2, 3, 4, 5]);
  const ib16 = u16s([3, 4, 5, 0]);
  const targets = Array.from({ length: 5 }, () => target());
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: targets[0], load: BLACK }] });
  list.draw(r, 3, 1, 3);
  list.endRender();
  list.beginRender({ color: [{ view: targets[1], load: BLACK }] });
  list.setIndexBuffer(ib32);
  list.drawIndexed(r, 3, 1, 3);
  list.endRender();
  list.beginRender({ color: [{ view: targets[2], load: BLACK }] });
  list.setIndexBuffer(ib16, 0, 'u16');
  list.drawIndexed(r, 3);
  list.endRender();
  list.beginRender({ color: [{ view: targets[3], load: BLACK }] });
  list.setIndexBuffer(ib32, 12);
  list.drawIndexed(r, 3);
  list.endRender();
  r.bindCbv(0, plainParams(RED, RIGHT));
  list.beginRender({ color: [{ view: targets[4], load: BLACK }] });
  list.setIndexBuffer(ib32);
  list.drawIndexed(r, 3, 2);
  list.endRender();
  await list.submit();
  const lr = async (t) => [...(await pixel(t, 2, 8)), ...(await pixel(t, 13, 8))];
  assertEqual(await lr(targets[0]), [...OFF, ...ON_RED], 'firstVertex');
  assertEqual(await lr(targets[1]), [...OFF, ...ON_RED], 'u32 indices, firstIndex');
  assertEqual(await lr(targets[2]), [...OFF, ...ON_RED], 'u16 indices');
  assertEqual(await lr(targets[3]), [...OFF, ...ON_RED], 'index buffer offset');
  assertEqual(await lr(targets[4]), [...ON_RED, ...ON_RED], 'instancing');
});

test('plain draws: a texture sampled in a fragment shader', async () => {
  // Row 0 (the top): red, green; row 1: blue, white.
  const t = new cs.Texture2D(2, 2, cs.R8G8B8A8_UNORM);
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  up.upload2d(new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]), t.rowPitch, 2, 2, 4);
  up.copyTo(t);
  const sampler = new cs.Sampler({ filter_min: cs.SAMPLER_FILTER_POINT, filter_mag: cs.SAMPLER_FILTER_POINT });
  const out = target();
  const r = new cs.Rasterizer(cs.wgsl.compile(PLAIN_WGSL, 'vs'), cs.wgsl.compile(PLAIN_WGSL, 'sampled'),
    { rtv: [out], cbv: [plainParams(RED)], srv: [t], samplers: [sampler] });
  r.clear([0, 0, 0, 0]);
  r.draw(6);
  // Pixel (2, 8) samples texel (0, 1), (13, 8) texel (1, 1): the bottom row.
  assertEqual(await pixel(out, 2, 8), [0, 0, 255, 255], 'left');
  assertEqual(await pixel(out, 13, 8), [255, 255, 255, 255], 'right');
  // Between the triangles: nothing drawn.
  assertEqual(await pixel(out, 8, 1), [0, 0, 0, 0], 'not drawn');
});

// Vertex buffers: positions per vertex (slot 0), a shift and a colour per instance (slot 1).
const VB_WGSL = `
struct Out { @builtin(position) pos: vec4<f32>, @location(0) colour: vec4<f32> }

@vertex
fn vs(@location(0) p: vec2<f32>, @location(3) shift: vec2<f32>, @location(5) colour: vec4<f32>) -> Out {
    return Out(vec4<f32>(p + shift, 0.0, 1.0), colour);
}

@fragment
fn ps(i: Out) -> @location(0) vec4<f32> { return i.colour; }`;

function vbRaster() {
  return new cs.Rasterizer(cs.wgsl.compile(VB_WGSL, 'vs'), cs.wgsl.compile(VB_WGSL, 'ps'), {
    rtvFormats: [cs.R8G8B8A8_UNORM],
    vertexBuffers: [
      { stride: 8, attributes: [{ location: 0, format: 'float32x2', offset: 0 }] },
      { stride: 12, perInstance: true, attributes: [{ location: 3, format: 'float32x2', offset: 0 }, { location: 5, format: 'unorm8x4', offset: 8 }] },
    ],
  });
}

// Per-instance data: an (x, y) shift and an RGBA8 colour.
function instances(list) {
  const data = new ArrayBuffer(list.length * 12);
  list.forEach(([x, y, rgba], i) => {
    new Float32Array(data, i * 12, 2).set([x, y]);
    new Uint8Array(data, i * 12 + 8, 4).set(rgba);
  });
  return gpuBytes(new Uint8Array(data), 0);
}

test('vertex buffers: per vertex and per instance, offsets, indexed draws', async () => {
  assert(cs.getCurrentDevice().hasVertexBuffers, 'hasVertexBuffers');
  const r = vbRaster();
  const positions = gpuBytes(new Float32Array([...TRI_L, ...TRI_R].flatMap((v) => [v[0], v[1]])), 0);
  const two = instances([[0, 0, [255, 0, 0, 255]], [RIGHT, 0, [0, 255, 0, 255]]]);
  const one = instances([[0, 0, [255, 0, 0, 255]]]);
  const ib = u16s([0, 1, 2, 0]);
  const targets = Array.from({ length: 3 }, () => target());
  const list = new cs.CommandList();
  // Two instances of the left triangle: red on the left, green moved to the right.
  list.beginRender({ color: [{ view: targets[0], load: BLACK }] });
  list.setVertexBuffer(0, positions);
  list.setVertexBuffer(1, two);
  list.draw(r, 3, 2);
  list.endRender();
  // A vertex buffer offset (3 vertices of 8 bytes): the right triangle.
  list.beginRender({ color: [{ view: targets[1], load: BLACK }] });
  list.setVertexBuffer(0, positions, 24);
  list.setVertexBuffer(1, one);
  list.draw(r, 3);
  list.endRender();
  // Indexed, from the same offset.
  list.beginRender({ color: [{ view: targets[2], load: BLACK }] });
  list.setVertexBuffer(0, positions, 24);
  list.setVertexBuffer(1, one);
  list.setIndexBuffer(ib, 0, 'u16');
  list.drawIndexed(r, 3);
  list.endRender();
  await list.submit();
  const lr = async (t) => [...(await pixel(t, 2, 8)), ...(await pixel(t, 13, 8))];
  assertEqual(await lr(targets[0]), [...ON_RED, 0, 255, 0, 255], 'instances');
  assertEqual(await lr(targets[1]), [...OFF, ...ON_RED], 'offset');
  assertEqual(await lr(targets[2]), [...OFF, ...ON_RED], 'indexed');
});

test('vertex buffers: refusals', async () => {
  const r = vbRaster();
  const positions = gpuBytes(new Float32Array(6), 0);
  await assertRejects(() => r.draw(3), /render pass/);
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: target(), load: BLACK }] });
  await assertRejects(() => list.draw(r, 3), /not bound/);
  list.setVertexBuffer(0, positions);
  list.setVertexBuffer(1, instances([[0, 0, [0, 0, 0, 0]]]));
  // Positions for 3 vertices: 4 need more.
  await assertRejects(() => list.draw(r, 4), /bytes of vertex buffer 0/);
  await assertRejects(() => list.setVertexBuffer(0, positions, 2), /multiple of 4/);
  list.endRender();
  await assertRejects(() => new cs.Rasterizer(cs.wgsl.compile(VB_WGSL, 'vs'), cs.wgsl.compile(VB_WGSL, 'ps'),
    { rtvFormats: [cs.R8G8B8A8_UNORM], vertexBuffers: [{ stride: 8, attributes: [{ location: 0, format: 'float33' }] }] }), /attribute format/);
});

test('plain draws: a multisampled target, resolved', async () => {
  assert(Array.from(cs.getSampleCounts(cs.R8G8B8A8_UNORM)).includes(4), 'four samples');
  // The long edges of PLAIN_WGSL's triangles are slanted.
  const edge = async (samples) => {
    const t = new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM, { samples });
    const r = new cs.Rasterizer(cs.wgsl.compile(PLAIN_WGSL, 'vs'), cs.wgsl.compile(PLAIN_WGSL, 'color'),
      { rtvFormats: [cs.R8G8B8A8_UNORM], samples, cbv: [plainParams([1, 1, 1, 1])] });
    const list = new cs.CommandList();
    list.beginRender({ color: [{ view: t, load: BLACK }] });
    list.draw(r, 6);
    list.endRender();
    if (samples === 1) {
      await list.submit();
      return reds(t);
    }
    const [resolved, again] = [target(), target()];
    list.resolve(t, resolved);
    await list.submit();
    await t.resolveToAsync(again);
    assertEqual(await reds(again), await reds(resolved), 'resolveTo and CommandList.resolve agree');
    return reds(resolved);
  };
  assert((await edge(1)).every((v) => v === 0 || v === 255), 'one sample per pixel is all or nothing');
  const resolved = await edge(4);
  const partial = resolved.filter((v) => v > 0 && v < 255);
  assert(partial.length > 0, 'the resolved edge has partly covered pixels');
  assert(partial.every((v) => [64, 128, 191].some((q) => Math.abs(v - q) <= 2)), `coverage in quarters: ${partial}`);
  assert(resolved.includes(0) && resolved.includes(255), 'inside and outside are untouched');
  // Row 8 crosses the left triangle from its base to its tip: covered on the left, not right.
  const at = (x, y) => resolved[y * 16 + x];
  assertEqual([at(1, 8), at(8, 1)], [255, 0], 'where the triangles are');
});

test('plain draws: push constants', async () => {
  const code = `
struct Push { color: vec4<f32>, shift: vec2<f32>, on: u32, pad: u32 }
var<immediate> push: Push;
@vertex
fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-0.1, 0.0));
    return vec4<f32>(p[id] + push.shift, 0.0, 1.0);
}
@fragment
fn ps() -> @location(0) vec4<f32> { return push.color * f32(push.on); }`;
  const make = () => new cs.Rasterizer(cs.wgsl.compile(code, 'vs'), cs.wgsl.compile(code, 'ps'), { rtvFormats: [cs.R8G8B8A8_UNORM], push_size: 32 });
  if (cs.getCurrentDevice().backend !== 'webgl2') {
    await assertRejects(make, /push|immediate/i);
    return;
  }
  const push = (color, x, on) => {
    const data = new ArrayBuffer(32);
    new Float32Array(data, 0, 6).set([...color, x, 0]);
    new Uint32Array(data, 24, 1).set([on]);
    return new Uint8Array(data);
  };
  const r = make();
  const t = target();
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: t, load: BLACK }] });
  list.draw(r, 3, 1, 0, 0, push(RED, 0, 1));
  list.draw(r, 3, 1, 0, 0, push([0, 1, 0, 1], RIGHT, 1));
  list.endRender();
  await list.submit();
  assertEqual([...(await pixel(t, 2, 8)), ...(await pixel(t, 13, 8))], [...ON_RED, 0, 255, 0, 255], 'each draw has its own');
});

test('a WebGL2 program has only what its entry points use', async () => {
  if (cs.getCurrentDevice().backend !== 'webgl2') return;
  // `other` is read by another entry point alone: `tint` keeps its slot all the same.
  const code = `
struct Params { color: vec4<f32> }
@group(0) @binding(0) var<uniform> other: Params;
@group(0) @binding(1) var<uniform> tint: Params;
fn only_vertex(id: u32) -> vec2<f32> { return vec2<f32>(f32(id >> 1u) * 4.0 - 1.0, f32(id & 1u) * 4.0 - 1.0); }
fn only_fragment(c: vec4<f32>) -> vec4<f32> { return c.bgra; }
fn unused_helper(x: f32) -> f32 { return x * 0.123; }
@vertex fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(only_vertex(id), 0.0, 1.0); }
@fragment fn ps() -> @location(0) vec4<f32> { return only_fragment(tint.color); }
@fragment fn ps_other() -> @location(0) vec4<f32> { return other.color * unused_helper(1.0); }`;
  const sources = [];
  const { shaderSource } = WebGL2RenderingContext.prototype;
  WebGL2RenderingContext.prototype.shaderSource = function (shader, source) { sources.push(source); return shaderSource.call(this, shader, source); };
  let r;
  try {
    r = new cs.Rasterizer(cs.wgsl.compile(code, 'vs'), cs.wgsl.compile(code, 'ps'),
      { rtvFormats: [cs.R8G8B8A8_UNORM], cbv: [rasterParams([0, 1, 0, 1]), rasterParams([1, 0, 0, 1])] });
  } finally { WebGL2RenderingContext.prototype.shaderSource = shaderSource; }
  const t = target();
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: t, load: BLACK }] });
  list.draw(r, 3);
  list.endRender();
  await list.submit();
  assertEqual(await pixel(t, 8, 8), [0, 0, 255, 255], 'the second constant buffer, red and blue swapped');
  const [vs, ps] = [sources.find((s) => s.includes('gl_Position')), sources.find((s) => !s.includes('gl_Position'))];
  // By what the functions do: their names do not reach the GLSL.
  const [vertex, fragment, unused] = ['>> 1u', '.zyxw', '0.123'];
  assert(vs.includes(vertex) && ps.includes(fragment), 'what a stage calls is there');
  assert(!vs.includes(fragment) && !ps.includes(vertex), "the other stage's is not");
  assert(!sources.some((s) => s.includes(unused)), 'nor what neither calls');
});

test('plain draws: indirect', async () => {
  const r = new cs.Rasterizer(cs.wgsl.compile(PLAIN_WGSL, 'vs'), cs.wgsl.compile(PLAIN_WGSL, 'color'),
    { rtvFormats: [cs.R8G8B8A8_UNORM], cbv: [plainParams(RED)] });
  // Two draws 20 bytes apart after 4 bytes: the left triangle, the right one.
  const args = u32s([99, 3, 1, 0, 0, 99, 3, 1, 3, 0]);
  const indexed = u32s([3, 1, 3, 0, 0]);
  const ib = u32s([0, 1, 2, 3, 4, 5]);
  const targets = Array.from({ length: 3 }, () => target());
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: targets[0], load: BLACK }] });
  list.drawIndirect(r, args, 24);
  list.endRender();
  list.beginRender({ color: [{ view: targets[1], load: BLACK }] });
  list.drawIndirect(r, args, 4, 2, 20);
  list.endRender();
  list.beginRender({ color: [{ view: targets[2], load: BLACK }] });
  list.setIndexBuffer(ib);
  list.drawIndexedIndirect(r, indexed);
  list.endRender();
  await list.submit();
  const lr = async (t) => [...(await pixel(t, 2, 8)), ...(await pixel(t, 13, 8))];
  assertEqual(await lr(targets[0]), [...OFF, ...ON_RED], 'at an offset');
  assertEqual(await lr(targets[1]), [...ON_RED, ...ON_RED], 'two draws');
  assertEqual(await lr(targets[2]), [...OFF, ...ON_RED], 'indexed');
});

test('plain draws: a reusable list, replayed', async () => {
  const params = plainParams(RED);
  const r = new cs.Rasterizer(cs.wgsl.compile(PLAIN_WGSL, 'vs'), cs.wgsl.compile(PLAIN_WGSL, 'color'),
    { rtvFormats: [cs.R8G8B8A8_UNORM], cbv: [params] });
  const [t, copy] = [target(), target()];
  const list = new cs.CommandList({ reusable: true });
  list.beginRender({ color: [{ view: t, load: BLACK }] });
  list.draw(r, 3);
  list.endRender();
  list.copy(t, copy);
  const recorded = list.finish();
  for (const [color, expected] of [[RED, ON_RED], [BLUE, [0, 0, 255, 255]], [RED, ON_RED]]) {
    params.upload(new Float32Array(color));
    await recorded.submit();
    assertEqual([...(await pixel(copy, 2, 8)), ...(await pixel(copy, 13, 8))], [...expected, ...OFF], `submit with ${color}`);
  }
});

// Draw `(rasterizer, uniform)` pairs into a target cleared to black and a depth target cleared to `clear`.
async function depthPass(clear, draws) {
  const t = target();
  const d = target(cs.D32_FLOAT);
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: t, load: BLACK }], depth: { view: d, load: clear } });
  for (const [r, u] of draws) {
    r.bindCbv(0, u);
    list.draw(r, 3);
  }
  list.endRender();
  await list.submit();
  return t;
}

test('render pass: several draws in one pass', STORAGE, async () => {
  const r = passRaster(verts(TRI_L));
  const t = target();
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: t, load: BLACK }] });
  r.bindCbv(0, uniform(RED));
  list.draw(r, 3);
  r.bindCbv(0, uniform(BLUE, { dx: RIGHT }));
  list.draw(r, 3, 2);
  list.endRender();
  await list.submit();
  assertEqual(await pixel(t, 2, 8), [0, 0, 255, 255], 'second draw, first instance');
  assertEqual(await pixel(t, 13, 8), [0, 0, 255, 255], 'second draw, second instance');
});

// Every red value of an ordinary RGBA8 texture.
async function reds(texture) {
  const rb = new cs.Buffer(texture.size, cs.HEAP_READBACK);
  texture.copyTo(rb);
  const all = await rb.readback2d(texture.rowPitch, texture.width, texture.height, 4);
  return Array.from(all).filter((_, i) => i % 4 === 0);
}

test('msaa: a resolved edge has intermediate coverage', STORAGE, async () => {
  assertEqual(cs.getSampleCounts(cs.R8G8B8A8_UNORM), [1, 4], 'WebGPU multisamples at 4');
  // A triangle whose long edge crosses the target at a slant, white on black.
  const slanted = verts([[-1, -1, 0, 1], [-1, 1, 0, 1], [0.8, -0.6, 0, 1]]);
  const edge = async (samples) => {
    const t = new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM, { samples });
    assert(t.samples === samples, 'Texture2D.samples');
    const r = passRaster(slanted, { samples });
    r.bindCbv(0, uniform([1, 1, 1, 1]));
    const list = new cs.CommandList();
    list.beginRender({ color: [{ view: t, load: BLACK }] });
    list.draw(r, 3);
    list.endRender();
    if (samples === 1) {
      await list.submit();
      return reds(t);
    }
    const resolved = target();
    list.resolve(t, resolved);
    await list.submit();
    const again = target();
    await t.resolveToAsync(again);
    assertEqual(await reds(again), await reds(resolved), 'resolveTo and CommandList.resolve agree');
    return reds(resolved);
  };
  const plain = await edge(1);
  assert(plain.every((v) => v === 0 || v === 255), 'one sample per pixel is all or nothing');
  const resolved = await edge(4);
  const partial = resolved.filter((v) => v > 0 && v < 255);
  assert(partial.length > 0, 'the resolved edge has partly covered pixels');
  assert(partial.every((v) => [64, 128, 191].some((q) => Math.abs(v - q) <= 2)), `coverage in quarters: ${partial}`);
  assert(resolved.includes(0) && resolved.includes(255), 'inside and outside are untouched');
});

test('msaa: refusals', STORAGE, async () => {
  const multi = new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM, { samples: 4 });
  const plain = target();
  await assertRejects(() => new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM, { samples: 3 }), /sample/);
  await assertRejects(() => new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM, { samples: 8 }), /sample/);
  await assertRejects(() => new cs.Texture2D(16, 16, cs.R8G8B8A8_UNORM, { samples: 4, mips: 2 }), /one mip/);
  await assertRejects(() => multi.copyTo(new cs.Buffer(plain.size, cs.HEAP_READBACK)), /resolve it first/);
  await assertRejects(() => multi.copyTo(plain), /resolve it first/);
  await assertRejects(() => plain.resolveTo(target()), /multisampled/);
  await assertRejects(() => multi.resolveTo(new cs.Texture2D(8, 16, cs.R8G8B8A8_UNORM)), /size/);
  // A pipeline of one sample in a pass of four.
  const r = passRaster(verts(TRI_L));
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: multi, load: BLACK }] });
  await assertRejects(() => list.draw(r, 3), /sample/);
});

test('render pass: reverse-Z', STORAGE, async () => {
  const greater = passRaster(verts(TRI_L), { dsvFormat: cs.D32_FLOAT, depth: { compare: 'greater-equal' } });
  // Cleared to 0: the nearer (bigger) draw wins.
  const t = await depthPass(0, [
    [greater, uniform(RED, { dz: 0.3 })],
    [greater, uniform(GREEN, { dz: 0.2 })],
    [greater, uniform(BLUE, { dz: 0.7, shift: RIGHT })],
    [greater, uniform(GREEN, { dz: 0.5, shift: RIGHT })],
  ]);
  assertEqual(await pixel(t, 2, 8), ON_RED, 'reverse-Z rejected the farther draw');
  assertEqual(await pixel(t, 13, 8), [0, 0, 255, 255], 'reverse-Z kept the nearer draw');
});

test('render pass: viewport and scissor', STORAGE, async () => {
  const r = passRaster(verts(TRI_FULL));
  const a = target();
  const b = target();
  const list = new cs.CommandList();
  list.beginRender({ color: [{ view: a, load: BLACK }] });
  list.setViewport(8, 0, 8, 8);
  r.bindCbv(0, uniform(RED));
  list.draw(r, 3);
  list.endRender();
  list.beginRender({ color: [{ view: b, load: BLACK }] });
  list.setScissor(0, 8, 8, 8);
  r.bindCbv(0, uniform(GREEN));
  list.draw(r, 3);
  list.endRender();
  await list.submit();
  assertEqual(await pixel(a, 12, 4), ON_RED, 'inside the viewport');
  assertEqual(await pixel(a, 4, 4), OFF, 'outside the viewport');
  assertEqual(await pixel(b, 4, 12), [0, 255, 0, 255], 'inside the scissor');
  assertEqual(await pixel(b, 12, 12), OFF, 'outside the scissor');
});

test('render pass: indexed draws', STORAGE, async () => {
  const r = passRaster(verts([...TRI_L, ...TRI_R]));
  const ib32 = u32s([0, 1, 2, 3, 4, 5]);
  const ib16 = u16s([3, 4, 5, 0]);
  const args = u32s([0, 0, 0, 0, 0]);
  const fill = new cs.Compute(cs.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> a: array<u32>;
@compute @workgroup_size(1)
fn main() { a[0] = 3u; a[1] = 1u; a[2] = 3u; a[3] = 0u; a[4] = 0u; }`), { uav: [args] });
  const targets = Array.from({ length: 6 }, () => target());
  const red = uniform(RED);
  const redRight = uniform(RED, { dx: RIGHT });
  const list = new cs.CommandList();
  list.dispatch(fill, 1, 1, 1);
  // u32, firstIndex.
  list.beginRender({ color: [{ view: targets[0], load: BLACK }] });
  r.bindCbv(0, red);
  list.setIndexBuffer(ib32);
  list.drawIndexed(r, 3, 1, 3);
  list.endRender();
  // u16.
  list.beginRender({ color: [{ view: targets[1], load: BLACK }] });
  list.setIndexBuffer(ib16, 0, 'u16');
  list.drawIndexed(r, 3);
  list.endRender();
  // baseVertex.
  list.beginRender({ color: [{ view: targets[2], load: BLACK }] });
  list.setIndexBuffer(ib32, 0, 'u32');
  list.drawIndexed(r, 3, 1, 0, 3);
  list.endRender();
  // Instancing.
  list.beginRender({ color: [{ view: targets[3], load: BLACK }] });
  r.bindCbv(0, redRight);
  list.setIndexBuffer(ib32);
  list.drawIndexed(r, 3, 2);
  list.endRender();
  // Indirect, with arguments written by the dispatch above.
  list.beginRender({ color: [{ view: targets[4], load: BLACK }] });
  r.bindCbv(0, red);
  list.setIndexBuffer(ib32);
  list.drawIndexedIndirect(r, args);
  list.endRender();
  // Index buffer offset (bytes).
  list.beginRender({ color: [{ view: targets[5], load: BLACK }] });
  list.setIndexBuffer(ib32, 12);
  list.drawIndexed(r, 3);
  list.endRender();
  await list.submit();
  const lr = async (t) => [...(await pixel(t, 2, 8)), ...(await pixel(t, 13, 8))];
  assertEqual(await lr(targets[0]), [...OFF, ...ON_RED], 'u32 indices, firstIndex');
  assertEqual(await lr(targets[1]), [...OFF, ...ON_RED], 'u16 indices');
  // WebGPU's vertex_index includes the base vertex.
  assertEqual(await lr(targets[2]), [...OFF, ...ON_RED], 'baseVertex');
  assertEqual(await lr(targets[3]), [...ON_RED, ...ON_RED], 'instancing');
  assertEqual(await lr(targets[4]), [...OFF, ...ON_RED], 'drawIndexedIndirect');
  assertEqual(await lr(targets[5]), [...OFF, ...ON_RED], 'index buffer offset');
});

test('render pass: argument errors', STORAGE, async () => {
  const t = target();
  const d = target(cs.D32_FLOAT);
  const list = new cs.CommandList();
  await assertRejects(() => list.beginRender({ color: [{ view: t, load: [1, 0, 0] }] }), /clear value/);
  await assertRejects(() => list.beginRender({ color: [{ view: t, load: 0.5 }] }), /clear value/);
  await assertRejects(() => list.beginRender({ color: [{ view: t, load: BLACK }], depth: { view: d, load: [1] } }), /clear value/);
  await assertRejects(() => list.beginRender({ color: [{ view: t, load: BLACK }], depth: { view: d, load: 'clear' } }), /clear value/);
  await assertRejects(() => passRaster(verts(TRI_L), { blend: [{ writeMask: 16 }] }), /writeMask/);
  const ib = u32s([0, 1, 2]);
  list.beginRender({ color: [{ view: t, load: BLACK }] });
  await assertRejects(() => list.setIndexBuffer(ib, -4), /offset/);
  await assertRejects(() => list.setIndexBuffer(ib, 2.5), /offset/);
  await assertRejects(() => list.setBlendConstant([1, 1, 1]), /blend constant/);
  await assertRejects(() => list.setBlendConstant([1, 1, 1, 1, 1]), /blend constant/);
  list.setBlendConstant([1, 1, 1, 1]);
  await assertRejects(() => list.drawIndexedIndirect(passRaster(verts(TRI_L)), u32s([0, 0, 0, 0, 0]), -4), /offset/);
});

async function presented(canvas) {
  // The WebGPU canvas content is readable until the end of the current task.
  const c2d = new OffscreenCanvas(canvas.width, canvas.height).getContext('2d');
  c2d.drawImage(canvas, 0, 0);
  return c2d.getImageData(0, 0, canvas.width, canvas.height).data;
}

for (const [label, format] of [['copy', cs.B8G8R8A8_UNORM], ['converting blit', cs.R8G8B8A8_UNORM]]) {
  test(`swapchain present (${label})`, STORAGE, async () => {
    const canvas = document.createElement('canvas');
    canvas.width = 16;
    canvas.height = 16;
    document.getElementById('canvases').appendChild(canvas);
    const shader = cs.wgsl.compile(`
@group(0) @binding(0) var dst: texture_storage_2d<${format === cs.B8G8R8A8_UNORM ? 'bgra8unorm' : 'rgba8unorm'}, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { textureStore(dst, id.xy, vec4<f32>(1.0, 0.5, 0.0, 1.0)); }`);
    const t = new cs.Texture2D(8, 8, format);
    new cs.Compute(shader, { uav: [t] }).dispatch(1, 1, 1);
    const swapchain = new cs.Swapchain(canvas, cs.B8G8R8A8_UNORM);
    assert(swapchain.width === 16 && swapchain.height === 16, 'swapchain size');
    swapchain.present(t, 4, 4);
    const px = await presented(canvas);
    const at = (x, y) => Array.from(px.slice((y * 16 + x) * 4, (y * 16 + x) * 4 + 4));
    const orange = at(6, 6);
    assert(orange[0] === 255 && Math.abs(orange[1] - 128) <= 1 && orange[2] === 0, `inside: ${orange}`);
  });
}

test('swapchain present of an uploaded texture: position and orientation', async () => {
  const canvas = document.createElement('canvas');
  canvas.width = 16;
  canvas.height = 16;
  document.getElementById('canvases').appendChild(canvas);
  // Row 0 (the top) red, the other rows green.
  const t = new cs.Texture2D(8, 8, cs.R8G8B8A8_UNORM);
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  const data = new Uint8Array(8 * 8 * 4);
  for (let i = 0; i < 64; i++) data.set(i < 8 ? [255, 0, 0, 255] : [0, 255, 0, 255], i * 4);
  up.upload2d(data, t.rowPitch, 8, 8, 4);
  up.copyTo(t);
  const swapchain = new cs.Swapchain(canvas, cs.R8G8B8A8_UNORM);
  swapchain.present(t, 4, 4);
  const px = await presented(canvas);
  const at = (x, y) => Array.from(px.slice((y * 16 + x) * 4, (y * 16 + x) * 4 + 4));
  assertEqual(at(6, 4), [255, 0, 0, 255], 'top row');
  assertEqual(at(6, 8), [0, 255, 0, 255], 'below');
  assertEqual(at(1, 1), [0, 0, 0, 255], 'outside');
});

test('format caps', async () => {
  const caps = cs.getFormatCaps(cs.R8G8B8A8_UNORM);
  assert(caps.sampled && caps.render && caps.copy, `RGBA8 ${JSON.stringify(caps)}`);
  const none = cs.getFormatCaps(cs.NV12);
  assert(!none.sampled && !none.copy, 'NV12 is unsupported on WebGPU');
  assert(cs.getBlockSize(cs.BC7_UNORM) === 16 && cs.getBlockExtent(cs.ASTC_6X6_UNORM).join() === '6,6', 'block metadata');
  if (cs.getFormatCaps(cs.BC7_UNORM).sampled) {
    const t = new cs.Texture2D(8, 8, cs.BC7_UNORM);
    const l = t.planeLayout();
    assert(l.blocksWide === 2 && l.blocksHigh === 2 && l.blockSize === 16 && l.rowPitch === 256, `BC7 layout ${JSON.stringify(l)}`);
  }
});

test('views: one slice and one mip', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main() { output[0] = textureLoad(source, vec2<i32>(0, 0), 0); }`);
  const t = new cs.Texture2D(4, 4, cs.R32G32B32A32_FLOAT, { slices: 3, mips: 2 });
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  for (let s = 0; s < 3; s++) {
    for (let m = 0; m < 2; m++) {
      const side = 4 >> m;
      const l = t.planeLayout(m);
      up.upload2d(new Float32Array(side * side * 4).fill(s * 10 + m), l.rowPitch, side, side, 16);
      up.copyTo(t, { dst_slice: s, dst_mip: m });
    }
  }
  const out = new cs.Buffer(16);
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  new cs.Compute(shader, { srv: [t.view({ slices: [2, 3], mips: [1, 2] })], uav: [out] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  assertEqual(f32(await rb.readback()), [21, 21, 21, 21]);
  await assertRejects(() => t.view({ slices: [2, 5] }), /slice/);
  await assertRejects(() => t.view({ format: cs.R32G32B32A32_UINT }), /family|format/i);
});

test('samplers: mip filter, border, errors', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main() {
  output[0] = textureSampleLevel(source, smp, vec2<f32>(0.5, 0.5), 0.5);
  output[1] = textureSampleLevel(source, smp, vec2<f32>(1.5, -0.5), 0.0);
}`);
  // RGBA8 is filterable everywhere; WebGPU filters RGBA32F only with float32-filterable
  const t = new cs.Texture2D(2, 2, cs.R8G8B8A8_UNORM, { mips: 2 });
  const up = new cs.Buffer(t.size, cs.HEAP_UPLOAD);
  up.upload2d(new Uint8Array(16).fill(0), t.planeLayout(0).rowPitch, 2, 2, 4);
  up.copyTo(t, { dst_mip: 0 });
  up.upload2d(new Uint8Array(4).fill(255), t.planeLayout(1).rowPitch, 1, 1, 4);
  up.copyTo(t, { dst_mip: 1 });
  const linear = { filter_min: cs.SAMPLER_FILTER_LINEAR, filter_mag: cs.SAMPLER_FILTER_LINEAR, filter_mip: cs.SAMPLER_FILTER_LINEAR };
  let sampler;
  try {
    sampler = new cs.Sampler({ ...linear, address_mode_u: cs.SAMPLER_ADDRESS_MODE_BORDER, address_mode_v: cs.SAMPLER_ADDRESS_MODE_BORDER, border: cs.SAMPLER_BORDER_COLOR_OPAQUE_WHITE });
  } catch (e) {
    assert(/border/.test(String(e.message || e)), `unexpected error: ${e.message || e}`);
    sampler = null; // WebGPU has no border colours without the native-only feature
  }
  if (sampler) {
    const out = new cs.Buffer(32);
    const rb = new cs.Buffer(32, cs.HEAP_READBACK);
    new cs.Compute(shader, { srv: [t], uav: [out], samplers: [sampler] }).dispatch(1, 1, 1);
    out.copyTo(rb);
    const r = f32(await rb.readback());
    assert(Math.abs(r[0] - 0.5) < 0.02, `trilinear at LOD 0.5: ${r[0]}`); // 8-bit filtering: 127 or 128 of 255
    assertEqual(r.slice(4), [1, 1, 1, 1], 'border');
  }
  // with clamp instead of a border, the mip filter alone
  const clamped = new cs.Sampler({ ...linear, address_mode_u: cs.SAMPLER_ADDRESS_MODE_CLAMP, address_mode_v: cs.SAMPLER_ADDRESS_MODE_CLAMP });
  const out = new cs.Buffer(32);
  const rb = new cs.Buffer(32, cs.HEAP_READBACK);
  new cs.Compute(shader, { srv: [t], uav: [out], samplers: [clamped] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  assert(Math.abs(f32(await rb.readback())[0] - 0.5) < 0.02, 'trilinear at LOD 0.5 (clamp)');
  new cs.Sampler({ ...linear, anisotropy: 16 });
  await assertRejects(() => new cs.Sampler({ anisotropy: 4 }), /anisotropy/);
  await assertRejects(() => new cs.Sampler({ lod_min: 2, lod_max: 1 }), /lod/i);
});

test('comparison sampler over a cleared depth target', STORAGE, async () => {
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var smp: sampler_comparison;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(1)
fn main() {
  output[0] = textureSampleCompareLevel(depth, smp, vec2<f32>(0.5, 0.5), 0.4);
  output[1] = textureSampleCompareLevel(depth, smp, vec2<f32>(0.5, 0.5), 0.6);
}`);
  const d = new cs.Texture2D(4, 4, cs.D32_FLOAT);
  const list = new cs.CommandList();
  list.beginRender({ color: [], depth: { view: d, load: 0.5 } });
  list.endRender();
  await list.submit();
  const out = new cs.Buffer(8, { stride: 4 });
  const rb = new cs.Buffer(8, cs.HEAP_READBACK);
  new cs.Compute(shader, { srv: [d], uav: [out], samplers: [new cs.Sampler({ compare: 'less-equal' })] }).dispatch(1, 1, 1);
  out.copyTo(rb);
  // less-equal passes when the reference is <= the stored depth
  assertEqual(f32(await rb.readback()), [1, 0]);
  // a valid stencil on a depth-stencil target
  if (cs.getFormatCaps(cs.D32_FLOAT_S8X24_UINT).depth) {
    const ds = new cs.Texture2D(4, 4, cs.D32_FLOAT_S8X24_UINT);
    for (const stencil of ['load', 0, 7, 255, 'dont-care']) {
      const l = new cs.CommandList();
      l.beginRender({ color: [], depth: { view: ds, load: 0.5, stencil } });
      l.endRender();
      await l.submit();
    }
  }
  // stencil clear values are integers from 0 to 255 (a bad one is refused before anything is recorded)
  for (const bad of [256, -1, 1.5, true, 'x']) {
    const l = new cs.CommandList();
    assert((() => { try { l.beginRender({ color: [], depth: { view: d, load: 0.5, stencil: bad } }); return false; } catch (e) { return /stencil/.test(String(e.message || e)); } })(), `stencil ${bad} is refused`);
  }
});

test('bad view ranges and option values are refused', async () => {
  const t = new cs.Texture2D(4, 4, cs.R8G8B8A8_UNORM, { slices: 4, mips: 3 });
  const fails = (fn, pattern) => {
    try { fn(); } catch (e) { assert(pattern.test(String(e.message || e)), `unexpected error: ${e.message || e}`); return; }
    throw new Error('expected an error');
  };
  fails(() => t.view({ mips: [1, 1] }), /mips/);
  fails(() => t.view({ slices: [3, 1] }), /slices/);
  fails(() => t.view({ slices: 2 }), /slices/);
  fails(() => t.view({ mips: [0.5, 2] }), /mips/);
  fails(() => new cs.Sampler({ address_mode_u: -1 }), /address/);
  fails(() => new cs.Sampler({ filter_min: 1.5 }), /filter/);
  fails(() => new cs.Texture2D(4, 4, cs.R8G8B8A8_UNORM, { mutable_format: 'false' }), /mutable_format/);
  const b = new cs.Buffer(256, cs.HEAP_UPLOAD);
  fails(() => b.copyTo(t, { src_plane: 1.5 }), /src_plane/);
  fails(() => b.copyTo(t, { dst_slice: -1 }), /dst_slice/);
  t.view({ mips: [1, 3], slices: [0, 4] });
  // a range end past 2^32 is refused, not taken as "to the end"
  fails(() => t.view({ slices: [1, 1 + 0xFFFFFFFF] }), /overflows/);
  fails(() => t.planeLayout(0.5), /plane layout mip/);
  fails(() => t.planeLayout(0, -1), /plane layout plane/);
});

test('mips: 0 is the full chain', async () => {
  const t = new cs.Texture2D(8, 8, cs.R8G8B8A8_UNORM, { mips: 0 });
  assertEqual(t.planeLayout(3).width, 1);
  let refused = false;
  try { t.planeLayout(4); } catch (e) { refused = true; }
  assert(refused, 'an 8x8 texture has 4 mips');
});

test('64-bit atomics: none in browsers', async () => {
  const device = cs.getCurrentDevice();
  assert(device.hasInt64Atomics === false, `hasInt64Atomics ${device.hasInt64Atomics}`);
  assert(device.hasInt64AtomicsShared === false, `hasInt64AtomicsShared ${device.hasInt64AtomicsShared}`);
});

test('timestamps (or Unsupported in browsers)', async () => {
  const device = cs.getCurrentDevice();
  if (!device.hasTimestamps) {
    let error = null;
    try { device.createTimestamps(2); } catch (e) { error = e; }
    assert(error instanceof Error && /^unsupported:/.test(error.message), `createTimestamps without timestamps is Unsupported: ${error}`);
    assert(device.timestampPeriodNs === 0, `period ${device.timestampPeriodNs}`);
    return;
  }
  const q = device.createTimestamps(2);
  assert(q instanceof cs.Timestamps, 'a Timestamps wrapper');
  const bad = device.createCommandList();
  for (const index of [-1, 0.5, NaN]) {
    let error = null;
    try { bad.writeTimestamp(q, index); } catch (e) { error = e; }
    assert(error && /index must be a non-negative integer/.test(error.message), `index ${index}: ${error}`);
  }
  const rb = new cs.Buffer(16, cs.HEAP_READBACK);
  const cl = device.createCommandList();
  cl.writeTimestamp(q, 0);
  cl.writeTimestamp(q, 1);
  cl.resolveTimestamps(q, [0, 2], rb);
  await cl.submit();
  const t = new BigUint64Array((await rb.readback()).buffer);
  assert(t[0] !== 0n && t[0] <= t[1], `${t}`);
});

test('labels and debug groups', STORAGE, async () => {
  const b = new cs.Buffer(16);
  assert(b.label === null, 'no label yet');
  b.setLabel('shadow cascades');
  assert(b.label === 'shadow cascades');
  const cl = cs.getCurrentDevice().createCommandList();
  cl.setLabel('frame');
  cl.pushGroup('frame');
  cl.marker('start');
  cl.popGroup();
  await cl.submit();
  const open = cs.getCurrentDevice().createCommandList();
  open.pushGroup('frame');
  await assertRejects(() => open.submit(), /open debug groups: frame/);
  // Other errors keep their shape: an Error, not a DeviceLost.
  let refused = null;
  try { cs.getCurrentDevice().createCommandList().popGroup(); } catch (e) { refused = e; }
  assert(refused instanceof Error && !(refused instanceof cs.DeviceLost), `popGroup with no open group: ${refused}`);
  assert(/pop_group with no open debug group/.test(refused.message), refused.message);
  // Pipelines and samplers take labels too.
  new cs.Sampler({}).setLabel('linear');
  new cs.Compute(cs.wgsl.compile('@compute @workgroup_size(1) fn main() {}')).setLabel('nothing');
  const t = new cs.Texture2D(4, 4, cs.R8G8B8A8_UNORM);
  new cs.Rasterizer(cs.wgsl.compile(RASTER, 'up'), cs.wgsl.compile(RASTER, 'one'), { rtv: [t], cbv: [rasterParams([0, 1, 0, 1])] }).setLabel('raster');
});

test('a lost device throws DeviceLost', async () => {
  const device = await cs.requestDevice();
  assert(!device.isLost, 'a fresh device is not lost');
  const rb = new cs.Buffer(16, { heap_type: cs.HEAP_READBACK, device });
  device._debugLose('test hook');
  assert(device.isLost);
  let error = null;
  try { device.createCommandList(); } catch (e) { error = e; }
  assert(error instanceof cs.DeviceLost && error instanceof Error, `got ${error}`);
  assert(error.name === 'DeviceLost' && /test hook/.test(error.message), `${error.name}: ${error.message}`);
  assert(error.reason === 'test hook' && error.report === null, JSON.stringify({ reason: error.reason, report: error.report }));
  // A promise rejects with it too.
  let rejected = null;
  try { await rb.readback(); } catch (e) { rejected = e; }
  assert(rejected instanceof cs.DeviceLost && rejected.reason === 'test hook', `readback: ${rejected}`);
});

test('a lost device with breadcrumbs carries a report', STORAGE, async () => {
  const device = await cs.requestDevice({ breadcrumbs: true });
  const cl = device.createCommandList();
  cl.setLabel('frame');
  await cl.submit();
  device._debugLose('test hook');
  let error = null;
  try { device.createCommandList(); } catch (e) { error = e; }
  assert(error instanceof cs.DeviceLost, `got ${error}`);
  const r = error.report;
  const keys = JSON.stringify(Object.keys(r).sort());
  assert(keys === JSON.stringify(['details', 'faultAddress', 'faultResources', 'lastCompleted', 'list', 'openGroups', 'queue']), keys);
  // WebGPU: every fence reads done, so the last list is named; a core-only report (no details).
  assert(r.list === 'frame' && r.openGroups.length === 0 && r.lastCompleted === null, JSON.stringify(r));
  assert(r.faultAddress === null && r.faultResources.length === 0 && r.details === '' && r.queue === 'main', JSON.stringify(r));
});

const COUNT_WGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main() { data[0] = data[0] + 1u; }`;

// Spec 2026-12-02 §8 tests 1, 2 and 4 for JS: WebGPU command buffers run once, so recorded lists replay.
test('reusable lists: a counter runs once per submit', STORAGE, async () => {
  assert(cs.getCurrentDevice().hasReusableLists, 'WebGPU has reusable lists (replayed)');
  const data = gpuU32([0]);
  const count = new cs.Compute(cs.wgsl.compile(COUNT_WGSL), { uav: [data] });
  const list = new cs.CommandList({ reusable: true });
  list.dispatch(count, 1, 1, 1);
  const recorded = list.finish();
  assert(recorded instanceof cs.RecordedList, 'finish returns a RecordedList');
  // Each submit is queued before it returns: five in flight, then one wait.
  await Promise.all(Array.from({ length: 5 }, () => recorded.submit()));
  assertEqual(await readU32(data), [5]);
  await assertRejects(() => list.submit(), /already submitted or finished/);
  // The device's factory takes the option too.
  const again = cs.getCurrentDevice().createCommandList({ reusable: true });
  again.dispatch(count, 1, 1, 1);
  await again.finish().submit();
  assertEqual(await readU32(data), [6]);
});

test('reusable lists: an upload between submits', STORAGE, async () => {
  const up = new cs.Buffer(256, cs.HEAP_UPLOAD);
  const src = gpuU32(new Array(64).fill(0));
  const dst = gpuU32(new Array(64).fill(0));
  const list = new cs.CommandList({ reusable: true });
  list.copy(up, src);
  list.dispatch(new cs.Compute(cs.wgsl.compile(DOUBLE_WGSL), { srv: [src], uav: [dst] }), 1, 1, 1);
  const recorded = list.finish();
  for (const k of [1, 2, 3]) {
    const values = Array.from({ length: 64 }, (_, i) => k * 100 + i);
    up.upload(new Uint32Array(values));
    await recorded.submit();
    assertEqual(await readU32(dst), values.map((v) => v * 2 + 1), `submit ${k}`);
  }
});

test('reusable lists: a rebind after finish does not reach the recorded list', STORAGE, async () => {
  const a = gpuU32([0]);
  const b = gpuU32([0]);
  const count = new cs.Compute(cs.wgsl.compile(COUNT_WGSL), { uav: [a] });
  const list = new cs.CommandList({ reusable: true });
  list.dispatch(count, 1, 1, 1);
  const recorded = list.finish();
  count.bindUav(0, b);
  await recorded.submit();
  assertEqual(await readU32(a), [1], 'the recorded buffer');
  assertEqual(await readU32(b), [0], 'the rebound buffer');
});

test('reusable lists: finish errors', async () => {
  const plain = new cs.CommandList();
  await assertRejects(() => plain.finish(), /create_reusable_command_list/);
  await assertRejects(() => plain.submit(), /already submitted or finished/);
  const open = new cs.CommandList({ reusable: true });
  open.pushGroup('open');
  await assertRejects(() => open.finish(), /debug group/);
  // A reusable list submits once like any list.
  const once = new cs.CommandList({ reusable: true });
  await once.submit();
  await assertRejects(() => once.finish(), /already submitted or finished/);
});

// Spec 2026-12-02-async-queues §8 for JS. WebGPU has one queue: the compute and copy queues
// alias it, and the test passes the same way it would with real ones.
test('queues: compute writes, main reads (aliased on WebGPU)', STORAGE, async () => {
  const device = cs.getCurrentDevice();
  assert(device.hasAsyncCompute === false && device.hasCopyQueue === false, 'WebGPU aliases every queue');
  assert(device.hasCopyTimestamps === device.hasTimestamps, `hasCopyTimestamps ${device.hasCopyTimestamps}`);
  const [main, compute, copy] = ['main', 'compute', 'copy'].map((k) => device.queue(k));
  assert([main.kind, compute.kind, copy.kind].join() === 'main,compute,copy', 'queue kinds');
  assert(compute.timestampPeriodNs === device.timestampPeriodNs, `period ${compute.timestampPeriodNs}`);
  assert(copy.timestampPeriodNs === (device.hasCopyTimestamps ? device.timestampPeriodNs : 0), `copy period ${copy.timestampPeriodNs}`);
  // 32 compute increments, each read into slot i by a main copy, submitted back to back.
  const n = 32;
  const data = gpuU32([0]);
  const count = new cs.Compute(cs.wgsl.compile(COUNT_WGSL), { uav: [data] });
  const rb = new cs.Buffer(4 * n, cs.HEAP_READBACK);
  for (let i = 0; i < n; i++) {
    const w = device.createCommandList('compute');
    assert(w.kind === 'compute', `kind ${w.kind}`);
    w.dispatch(count, 1, 1, 1);
    compute.submit(w);
    const r = new cs.CommandList({ device, kind: 'main' });
    r.copy(data, rb, { size: 4, dst_offset: 4 * i });
    r.submit();
  }
  await device.waitIdle();
  assertEqual(u32(await rb.readback()), Array.from({ length: n }, (_, i) => i + 1));

  // The refusals: a copy list can't dispatch (and stays usable); a list on another kind's queue.
  const c = device.createCommandList({ kind: 'copy' });
  await assertRejects(() => c.dispatch(count, 1, 1, 1), /copy command list/);
  c.copy(data, rb, { size: 4 });
  await assertRejects(() => main.submit(c), /submitted to the main queue/);
  await assertRejects(() => device.createCommandList('graphics'), /queue kind/);
  await assertRejects(() => device.queue(1), /queue kind/);

  // A fence of one queue waited by another, and a reusable compute list on its queue and routed.
  const w = device.createCommandList('compute');
  w.dispatch(count, 1, 1, 1);
  const fence = compute.submit(w);
  main.wait(fence);
  await fence;
  const list = device.createCommandList({ kind: 'compute', reusable: true });
  list.dispatch(count, 1, 1, 1);
  const recorded = list.finish();
  await assertRejects(() => main.submitRecorded(recorded), /submitted to the main queue/);
  await compute.submitRecorded(recorded);
  await recorded.submit();
  const r = device.createCommandList('copy');
  r.copy(data, rb, { size: 4 });
  await copy.submit(r);
  assertEqual(u32(await rb.readback(4)), [n + 3]);
});

// The page has GPUBuffer only with WebGPU, which STORAGE stands for.
test('finished work frees its buffers', STORAGE, () => countBuffers(async (live) => {
  const device = cs.getCurrentDevice();
  const copy = (list) => {
    const buffers = [new cs.Buffer(16), new cs.Buffer(16)];
    list.copy(...buffers);
    return () => buffers.forEach((b) => b.handle.free());
  };
  // Awaited: gone when the promise resolves.
  let list = new cs.CommandList();
  let free = copy(list);
  await list.submit();
  assert(live() === 2, `${live()} buffers before free`);
  free();
  assert(live() === 0, `${live()} buffers after submit and free`);
  // Freed while the work runs, which nobody awaits, and with the fence still held.
  list = new cs.CommandList();
  free = copy(list);
  const fence = device.queue('main').submit(list);
  free();
  await device.waitIdle();
  assert(live() === 0, `${live()} buffers after work not awaited`);
  assert(fence.done, 'done');
  // A recorded list keeps what it uses, its submissions do not.
  list = new cs.CommandList({ reusable: true });
  free = copy(list);
  const recorded = list.finish();
  await Promise.all([recorded.submit(), recorded.submit()]);
  free();
  assert(live() === 2, `${live()} buffers in a recorded list`);
  recorded.handle.free();
  assert(live() === 0, `${live()} buffers after the recorded list`);
}));

test('a finished fence still answers', STORAGE, async () => {
  const [device, other] = [await cs.requestDevice(), await cs.requestDevice()];
  const submit = () => new cs.Buffer(16, { device }).copyToSubmit(new cs.Buffer(16, { device }));
  const [awaited, left] = [submit(), submit()];
  await awaited;
  await device.waitIdle();
  for (const fence of [awaited, left]) {
    assert(fence.done, 'done');
    await fence;
    device.queue('copy').wait(fence);
    await assertRejects(() => other.queue('main').wait(fence), /another device's fence/);
  }
  // An error of the device rejects the next wait, once the browser reports it: Chrome tells the GPU
  // process of the texture with the submission after it.
  new cs.Texture2D(1 << 20, 1, cs.R8G8B8A8_UNORM, { device });
  submit();
  let reported = null;
  for (const end = performance.now() + 10000; !reported && performance.now() < end;) {
    await new Promise((resolve) => setTimeout(resolve));
    await awaited.wait().catch((e) => { reported = e; });
  }
  assert(reported && !(reported instanceof cs.DeviceLost), `an error of the device: ${reported}`);
  await awaited;
  // And a loss every wait.
  device._debugLose('test hook');
  for (const fence of [awaited, left]) {
    let error = null;
    try { await fence.wait(); } catch (e) { error = e; }
    assert(error instanceof cs.DeviceLost && error.reason === 'test hook', `wait: ${error}`);
    assert(fence.done, 'done on a lost device');
  }
});

test('dynamic offsets', STORAGE, async () => {
  const device = cs.getCurrentDevice();
  assert(device.hasDynamicConstantBuffers, 'dynamic constant buffers');
  const shader = cs.wgsl.compile(`
struct Record { value: u32 }
@group(0) @binding(0) var<uniform> record: Record;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(1)
fn main() { output[0] += record.value; }`);
  const records = new Uint32Array(256);
  for (let i = 0; i < 4; i++) records[i * 64] = 100 + i;
  const up = new cs.Buffer(1024, cs.HEAP_UPLOAD);
  up.upload(records);
  const cb = new cs.Buffer(1024);
  up.copyTo(cb);
  const output = new cs.Buffer(4, { stride: 4 });
  const compute = new cs.Compute(shader, { cbv: [cb], uav: [output], dynamicCbv: [16] });
  const list = new cs.CommandList();
  for (const i of [1, 3]) {
    list.setDynamicOffsets([i * cs.DYNAMIC_OFFSET_ALIGNMENT]);
    list.dispatch(compute, 1, 1, 1);
  }
  await assertRejects(() => list.setDynamicOffsets([100]), /multiple of 256|256/);
  await list.submit();
  compute.dispatch(1, 1, 1); // one-shot: offset 0
  const rb = new cs.Buffer(4, cs.HEAP_READBACK);
  output.copyTo(rb);
  assertEqual(u32(await rb.readback()), [101 + 103 + 100]);
  const none = new cs.CommandList();
  await assertRejects(() => none.dispatch(compute, 1, 1, 1), /offset/);
});

test('buffer view offset', STORAGE, async () => {
  const device = cs.getCurrentDevice();
  const offset = device.minBufferViewOffsetAlignment;
  assert(offset >= 16 && (offset & (offset - 1)) === 0, `alignment ${offset}`);
  const shader = cs.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = id.x + arrayLength(&data) * 100u; }`);
  const words = (offset + 256) / 4;
  const up = new cs.Buffer(words * 4, cs.HEAP_UPLOAD);
  up.upload(new Uint32Array(words).fill(0xdeadbeef));
  const b = new cs.Buffer(words * 4, { stride: 4 });
  up.copyTo(b);
  const view = b.view({ offset, size: 64 });
  assert(view.size === 64, `view size ${view.size}`);
  new cs.Compute(shader, { uav: [view] }).dispatch(1, 1, 1);
  const rb = new cs.Buffer(words * 4, cs.HEAP_READBACK);
  b.copyTo(rb);
  const got = u32(await rb.readback());
  const first = offset / 4;
  for (let i = 0; i < words; i++) {
    const want = i >= first && i < first + 16 ? 1600 + i - first : 0xdeadbeef;
    assert(got[i] === want, `word ${i}: expected ${want}, got ${got[i]}`);
  }
  await assertRejects(() => view.view({ size: 16 }), /view of a view/);
  await assertRejects(() => b.view({ offset: 4, size: 16 }), /offset|align/);
  await assertRejects(() => view.copyTo(rb), /view/);
});

const tools = { test, STORAGE, assert, assertEqual, assertRejects, countBuffers };
addTests(tools);

let backend;

/** Run every test on `options.backend` ('webgpu' or 'webgl2', default WebGPU). `onnxModels` and
 * `onnxCases` are where the files of scripts/onnx_models.py and scripts/onnx_conformance.py are served. */
export async function run(log, options = {}) {
  const started = performance.now();
  backend = options.backend;
  if (options.onnxModels) addModelTests(tools, options.onnxModels, log);
  if (options.onnxCases) addConformanceTest(tools, options.onnxCases, log);
  if (options.onnxSuite) addSuiteTest(tools, options.onnxSuite, log);
  await cs.init({ backend });
  const device = cs.getCurrentDevice();
  log(`device: ${device.name} (${device.backend})`);
  let failed = 0;
  let skipped = 0;
  const chosen = tests.filter(({ name }) => name.includes(options.filter ?? ''));
  if (!chosen.length) throw new Error(`no test has ${options.filter} in its name`);
  for (const { name, fn, storage } of chosen) {
    if (storage && !device.compute) {
      skipped++;
      continue;
    }
    try {
      await fn(log);
      const messages = cs.getCurrentDevice().debugMessages();
      if (messages.length) throw new Error(`${device.backend} validation: ${messages.join('; ')}`);
      log(`ok   ${name}`);
    } catch (e) {
      failed++;
      log(`FAIL ${name}: ${e.message || e}`);
    }
  }
  const summary = `${chosen.length - failed - skipped} passed, ${failed} failed, ${skipped} skipped in ${((performance.now() - started) / 1000).toFixed(2)}s`;
  log(summary);
  return { failed, summary };
}
