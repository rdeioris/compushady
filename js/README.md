# compushady for the web

GPU compute in the browser through WebGPU, with the same small API as the
[compushady](https://github.com/rdeioris/compushady) Python module. The core is the compushady
Rust crate (wgpu's WebGPU backend) compiled to WebAssembly.

```js
import * as compushady from 'compushady';

await compushady.init(); // loads the wasm module and opens the GPU

const shader = compushady.wgsl.compile(`
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = id.x * 2u; }`);

const buffer = new compushady.Buffer(16, { stride: 4 });
const readback = new compushady.Buffer(16, compushady.HEAP_READBACK);

const compute = new compushady.Compute(shader, { uav: [buffer] });
compute.dispatch(4, 1, 1);
buffer.copyTo(readback);

console.log(new Uint32Array((await readback.readback()).buffer)); // [0, 2, 4, 6]
```

## Differences from Python

Browsers cannot block, so:

- `init()` must be awaited before anything else (WebGPU devices are requested asynchronously).
- `readback()` / `readback2d()` return promises.
- `dispatch()` and `copyTo()` *queue* work: the GPU runs it in order, so a later `readback()`
  sees the results. Use `dispatchSubmit()` / `copyToSubmit()` for a `Fence` (`fence.done`,
  `await fence`) or `dispatchAsync()` / `copyToAsync()` for a promise.
- Keyword arguments become a trailing options object with the Python names:
  `new Compute(shader, { cbv: [a], srv: [b], uav: [c], samplers: [s], push_size: 16 })`,
  `new Buffer(size, { heap_type: HEAP_UPLOAD, stride: 4 })`, `src.copyTo(dst, { size: 16, dst_offset: 32 })`.
  Methods use camelCase (`uploadChunked`, `dispatchIndirect`, `bindUav`, `rowPitch`).
- Shaders: `wgsl.compile(source, entryPoint)`, `glsl.compile(source, entryPoint)`,
  `spirv.load(bytes)`. HLSL needs DXC, which does not run in browsers yet.
- `new Rasterizer(vs, ps, { rtv: [color], dsv: depth, cbv: [...] })` draws triangle lists
  (`draw(numVertices)`, `clear(color)`) with a vertex and a fragment shader, e.g. two entry
  points of one WGSL source (`wgsl.compile(source, 'vs')`, `wgsl.compile(source, 'ps')`). There
  are no vertex buffers (use `@builtin(vertex_index)` and SRVs), back faces are culled (clockwise
  front unless `ccw: true`), clip space is y-up and `dsv` is a `D32_FLOAT` texture with a
  less-than depth test. See `examples/pyramid.html`.
- `new Swapchain(canvas, format)` presents a `Texture2D` to a `<canvas>` (or `OffscreenCanvas`)
  and converts formats when they differ from the canvas'.
- WebGPU limits apply (as on the wgpu backend): no heaps, sparse resources, bindless or typed
  buffers; texture rows are 256-byte aligned (`rowPitch`); push constants are not available.

Pixel formats are the same DXGI numbers as `compushady.formats` and are exported both at the top
level and as `compushady.formats` (`getPixelSize(format)` included).

## Building

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <the wasm-bindgen version in Cargo.lock>
npm run build      # or: node build.mjs [--debug]
```

The output goes to `dist/`. `test/index.html` runs the test suite and `examples/mandelbrot.html`
animates a compute shader on a canvas: serve this directory over HTTP (for example
`python -m http.server -d js`) and open them in a WebGPU capable browser.
