# compushady for the web

GPU compute and drawing in the browser through WebGPU, with the same small API as the
[compushady](https://github.com/rdeioris/compushady) Python module. The core is the compushady
Rust crate (its `webgpu` backend, which calls the browser's WebGPU directly) compiled to WebAssembly.

Where the browser has no WebGPU, `init()` opens WebGL2 instead (its `webgl2` backend):
rasterizers only, no `Compute` or UAVs (`device.compute` is false). `init({ backend: 'webgl2' })`
asks for it explicitly; `device.backend` says which one you got. See the main README's
"WebGL2 limits".

```js
import * as compushady from 'compushady';
import { wgsl } from 'compushady/shaders';

await compushady.init(); // loads the wasm module and opens the GPU

const shader = wgsl.compile(`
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
- `dispatchIndirect` (on `Compute` and `CommandList`) throws for an offset that is not a
  multiple of 4, a readback buffer, or an `offset + 12` that overflows or runs past the buffer
  (stricter since 2026-12, as in Rust and Python).
- Shaders come from `compushady/shaders`, as Python's `compushady.shaders`:
  `import { wgsl, glsl, spirv } from 'compushady/shaders'` (or one language,
  `import * as wgsl from 'compushady/shaders/wgsl'`), then `wgsl.compile(source, entryPoint, target)`,
  `glsl.compile(source, entryPoint, target)` and `spirv.load(bytes)`; `ShaderBlob` is the
  compiled shader. `target` is accepted and ignored as in Python (GLSL takes `cs_*` only), WGSL
  `overrides` are not available yet. The same compilers are also exported by `compushady` itself
  (`compushady.wgsl`). HLSL needs DXC, which does not run in browsers yet.
- `new Rasterizer(vs, ps, { rtv: [color], dsv: depth, cbv: [...] })` draws triangle lists
  (`draw(numVertices)`, `clear(color)`) with a vertex and a fragment shader, e.g. two entry
  points of one WGSL source (`wgsl.compile(source, 'vs')`, `wgsl.compile(source, 'ps')`). Vertex
  shaders read `@builtin(vertex_index)` and SRVs, or vertex buffers (see
  below). Back faces are culled (clockwise
  front unless `ccw: true`), clip space is y-up and `dsv` is a `D32_FLOAT` texture with a
  less-than depth test. See `examples/pyramid.html`.
- `new Swapchain(canvas, format)` presents a `Texture2D` to a `<canvas>` (or `OffscreenCanvas`)
  and converts formats when they differ from the canvas'; canvases are SDR (`colorSpace` is always `"srgb"`).
- WebGPU limits apply: no heaps, sparse resources, bindless or typed
  buffers; texture rows are 256-byte aligned (`rowPitch`); push constants are not available.
- No 64-bit atomics: WebGPU has none, so `device.hasInt64Atomics` and
  `device.hasInt64AtomicsShared` are always false in browsers, and a shader using `atomic<u64>`
  fails to compile. The getters are there for code shared with native compushady (Rust, Python, C), where
  D3D12 and Vulkan have them.

Pixel formats are the same DXGI numbers as `compushady.formats` and are exported both at the top
level and as `compushady.formats` (`getPixelSize(format)` included).

## Formats, views and samplers

- `getFormatCaps(format)` returns `{sampled, filterable, storage, storageReadWrite, render, blend,
  depth, copy}` for the current device. BC, ETC2/EAC and ASTC formats are there when the adapter
  has them; `D24_UNORM_S8_UINT`, `NV12` and `P010` are not available on WebGPU.
- Textures take `{ mips: N, mutable_format: true }` (`mips: 0` is the full chain, as in Rust and
  Python); `mutable_format` allows a view in the sRGB twin.
- `resource.view({ mips: [start, stop], slices: [start, stop], format, plane, array })` binds part
  of a texture (`plane`: `PLANE_DEPTH`, `PLANE_STENCIL`). Views cannot be copied.
- `resource.planeLayout(mip, plane)` returns `{width, height, blocksWide, blocksHigh, blockSize,
  rowPitch, size}`, the layout of one mip and plane in a buffer.
- `new Sampler({ ..., filter_mip, anisotropy, compare, lod_min, lod_max, border })`: `compare` is
  a compare op name (`'less-equal'`, ...); border colours (`SAMPLER_ADDRESS_MODE_BORDER`) are
  refused in browsers.
- Copy regions take `src_plane` / `dst_plane`; the depth plane of `D32_FLOAT_S8X24_UINT` cannot be
  uploaded.
- A render pass depth target takes `stencil: 'load' | 'dont-care' | 0..255` (default
  `'dont-care'`).

## Multisampling

`new Texture2D(w, h, format, { samples: 4 })` is a multisampled render or depth target (WebGPU
has 4 samples per pixel only: `getSampleCounts(format)` is `[1, 4]`). A `Rasterizer` takes the
count of its `rtv`/`dsv`, or `samples: 4` with `rtvFormats`; `multi.resolveTo(texture)`
(`resolveToSubmit`, `resolveToAsync`, `CommandList.resolve`) averages the samples into an
ordinary texture, which is the one to read back or present.

## Vertex buffers

A rasterizer with `vertexBuffers` reads `@location` inputs through the GPU's vertex fetch, on
WebGPU and WebGL2 (`device.hasVertexBuffers`). Each slot has a layout; its buffer is set in a
render pass, so such a pipeline draws in `CommandList` render passes only:

```js
const r = new compushady.Rasterizer(vs, ps, {
  rtvFormats: [compushady.R8G8B8A8_UNORM],
  vertexBuffers: [
    { stride: 8, attributes: [{ location: 0, format: 'float32x2', offset: 0 }] },
    { stride: 12, perInstance: true, attributes: [
      { location: 1, format: 'float32x2', offset: 0 },
      { location: 2, format: 'unorm8x4', offset: 8 },
    ] },
  ],
});
const list = new compushady.CommandList();
list.beginRender({ color: [{ view: target, load: [0, 0, 0, 1] }] });
list.setVertexBuffer(0, positions);
list.setVertexBuffer(1, perInstance);
list.draw(r, 3, 2);
list.endRender();
await list.submit();
```

Formats are WebGPU's vertex format names (`float32`..`float32x4`, `float16x2`/`x4`,
`snorm16x2`/`x4`, `unorm16x2`/`x4`, `snorm8x4`, `unorm8x4`, `uint8x4`, `uint32`..`x4`,
`sint32`..`x4`). Offsets and strides are multiples of 4. Draws check that the bound buffers hold
the vertices and instances they read (indexed and indirect draws are not checked).

## Buffer views and dynamic constant buffers

- `buffer.view({ offset, size, stride, format })` binds a range of a buffer (as CBV, SRV or UAV)
  with its own stride or format; `offset` is a multiple of `device.minBufferViewOffsetAlignment`
  (256 on WebGPU). Views keep their buffer alive and cannot be copied or read back.
- `new Compute(shader, { cbv, dynamicCbv: [16] })` (and `Rasterizer`) makes CBV slots
  `0..dynamicCbv.length` (at most `MAX_DYNAMIC_CBV`, 8; windows in bytes, multiples of 16)
  dynamic: `list.setDynamicOffsets([offset, ...])` (multiples of
  `DYNAMIC_OFFSET_ALIGNMENT`, 256) picks the window each following dispatch or draw reads;
  one-shot calls read offset 0.
- There are no heap access declarations (Python's `heap_accesses`): WebGPU has no descriptor
  heaps or bindless pipelines.

`formats.js` (and `formats.d.ts`) are generated from the Python `formats.py` by
`node gen-formats.mjs`.

## Reusable command lists

A list that runs every frame can be recorded once and submitted again:

```js
const list = new compushady.CommandList({ reusable: true }); // or device.createCommandList({ reusable: true })
list.copy(upload, constants);          // per-frame data lives in buffers
list.dispatch(compute, 64, 1, 1);
const tick = list.finish();            // a compushady.RecordedList; `list` cannot be used afterwards
for (const frame of frames) {
  upload.upload(frame.constants);
  await tick.submit();                 // queued before it returns: several can be in flight
}
```

- Each submission runs the commands as recorded: push constants, copy regions, indirect offsets
  and the resources a pipeline is bound to (a `bind*` after `finish()` does not reach it).
  Per-submission data goes through the contents of buffers and textures, including indirect
  arguments.
- A submission reads the buffers when the GPU runs it: keep one recorded list per frame in flight,
  each with its own per-frame buffers.
- Browsers (WebGPU command buffers run once) record the list again from its log at each submission, so the saving is the
  application's own recording. Native D3D12 and Vulkan run the recorded lists again (see the Rust
  crate's README).
- `finish()` throws for a list made without `reusable`, or with a debug group open; the list is
  consumed either way. A reusable list can also be submitted once with `submit()`.
  `device.hasReusableLists` is true. There are no labels on a `RecordedList`, and no
  `TlasInstances` (WebGPU has no ray tracing).

## ONNX models

`compushady/onnx` runs ONNX vision models (classification, detection, segmentation) on WebGPU, as
Python's `compushady.onnx`: no other library, and the tensors are ordinary buffers of your device.

```js
import * as compushady from 'compushady';
import { Model, Session } from 'compushady/onnx';

await compushady.init();
const file = await fetch('yolo11n.onnx');
const model = new Model(await file.arrayBuffer());
console.log(model.inputs);            // [{ name: 'images', elementType: 'float', shape: [1, 3, 640, 640] }]
const session = new Session(model);   // { shapes: { images: [1, 3, 640, 640] } } when the file leaves them open
model.free();                         // the session does not need it

const { output0 } = await session.runArrays({ images: new Float32Array(3 * 640 * 640) }); // a Float32Array
```

From a picture, resized with its proportions and the rest grey, as YOLO models want:

```js
import { TextureToTensor } from 'compushady/onnx';

// `image`: an ImageBitmap, a <video>, an <img>... of `width` x `height`: `videoWidth` x `videoHeight`
// of a <video>, `naturalWidth` x `naturalHeight` of an <img>
const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
context.drawImage(image, 0, 0);
const picture = new compushady.Texture2D(width, height, compushady.R8G8B8A8_UNORM);
const staging = new compushady.Buffer(picture.size, compushady.HEAP_UPLOAD);
staging.upload2d(context.getImageData(0, 0, width, height).data, picture.rowPitch, width, height, 4);
staging.copyTo(picture);

const before = new TextureToTensor(picture, session.inputs.get('images'), { fit: 'letterbox', pad: 114 / 255 });
const list = new compushady.CommandList();
before.record(list);
session.record(list);
await list.submit();
// output.buffer is a Buffer; output.shape and output.elementType say what is in it
const output = session.outputs.get('output0');

const readback = new compushady.Buffer(output.buffer.size, compushady.HEAP_READBACK);
output.buffer.copyTo(readback);
const Values = output.elementType === 'int32' ? Int32Array : Float32Array;
const values = new Values((await readback.readback()).buffer); // output.shape says how to read them
const [x, y] = before.texturePoint(320, 200);  // a point of the input in the picture's pixels
```

- `session.inputs` and `session.outputs` are Maps by name, in the model's order.
- Tensors of int32 and int64 are both 32-bit integers on the GPU. Their `elementType` is `'int32'`,
  and `runArrays` takes and gives an `Int32Array` for them.
- `session.run()` queues a run on what the input buffers hold: a later copy or `readback` sees its
  results. `session.runSubmit()` also returns a `Fence` to await. Runs of one session share its
  buffers: each run overwrites the outputs of the one before, and `runArrays` the inputs too.
  `runArrays` calls may overlap: each copies its arrays in and out with its own run.
- When runs overlap, an error of the device rejects the promise that sees it first, not always the one
  of the run that caused it. After one, do not trust the other results in flight.
- `new Session` does its work before it returns (a tenth of a second or more for a large model): use a
  Worker if the page must stay smooth. `init`, the model, the session and its runs are then all in the
  Worker: a session cannot be posted to another thread.
- `new Session` throws for a model it cannot run, saying why, for example with the list of the operators
  that are missing. What only the browser finds, such as no memory for a buffer, rejects the first
  `await` instead.
- Export detectors without NonMaxSuppression, and with a free batch size to run several images at
  once. Half floats and quantized (int8) models are not supported: the docs of the [Rust
  module](https://github.com/rdeioris/compushady/blob/main/crates/compushady/src/onnx/mod.rs) list
  the operators and the limits.
- `session.free()` gives the GPU memory of the weights and of the buffers between the nodes back at
  once, or as soon as the runs already queued end: the garbage collector does not know how large they
  are. The buffers of `inputs` and `outputs` stay as long as you use them.
- Load models you do not trust in a Worker, which you can terminate: a hostile file can use a lot of
  memory, and the page does not get it back otherwise.
- `TextureToTensor` takes `mean`, `std` and `order: 'bgr'`. `new TensorToTexture(tensor, texture)` writes
  an output of 1, 3 or 4 channels into a texture with the output's width and height. There are no NV12
  and P010 textures on WebGPU.
- WebGL2 has no compute shaders: `new Session` throws there.

## Compute and copy queues

Native compushady gives each device a compute queue and a copy queue that run next to the main
one; the JavaScript API has the same calls, so code written for them runs in browsers too.
WebGPU has one queue, so in browsers every kind aliases it: the lists run in submission order on
that queue, with the same results and no overlap (`device.hasAsyncCompute` and
`device.hasCopyQueue` are false).

```js
const device = compushady.getCurrentDevice();
const step = device.createCommandList('compute'); // or new CommandList({ kind: 'compute' })
step.dispatch(simulate, 64, 1, 1);
step.submit();                                     // goes to the queue of its kind
const upload = device.createCommandList('copy');
upload.copy(staging, vertices);
device.queue('copy').submit(upload);               // the explicit form; returns a Fence
await device.waitIdle();                           // every queue
```

- Kinds are `'main'`, `'compute'` and `'copy'`. Compute lists record dispatches, copies, timestamps
  and barriers; copy lists record copies and barriers (and timestamps with `hasCopyTimestamps`).
  What a kind can't record throws, and the list stays usable. Depth and stencil copies are main
  only.
- `device.queue(kind)` returns a `Queue` with `submit(list)` and `submitRecorded(recorded)` (each
  takes only lists of its kind and returns a `Fence`), `wait(fence)` and `timestampPeriodNs`.
  `device.createCommandList({ kind, reusable: true })` records a reusable list for a kind.
- `device.waitIdle()` resolves when the work submitted on every queue is done. In browsers it
  submits an empty main list and waits for it, which covers every kind.
- Natively compushady makes each queue wait for the others where their lists use the same
  resources; see the Rust crate's README for the rules and the measurements.
- The device-lost `report` has no `queue` field (Rust, C and Python have one): in browsers every
  list runs on the one queue.

## Profiling and debugging

```js
const list = compushady.getCurrentDevice().createCommandList();
list.setLabel('frame 1');
list.pushGroup('shadows');
list.marker('cascade 0');
list.dispatch(compute, 64, 1, 1);
list.popGroup();
await list.submit();
```

- `setLabel(name)` names resources, `Compute`, `Rasterizer`, `Sampler` and `CommandList` objects;
  `resource.label` returns it, or `null`. WebGPU takes labels only at creation, so the label is
  stored for compushady's own errors and reports.
- `pushGroup(name)`, `popGroup()` and `marker(name)` record debug groups and markers. Groups must
  close in the list that opens them: `submit()` rejects with an error naming the open groups.
- Timestamps: `device.createTimestamps(count)` (a `compushady.Timestamps`),
  `list.writeTimestamp(queries, index)`, `list.resolveTimestamps(queries, [start, stop], buffer,
  offset)` (slots `start` up to, not including, `stop`, as u64 ticks) and
  `device.timestampPeriodNs`. Browsers have no timestamps inside encoders: `device.hasTimestamps`
  is false and `createTimestamps` throws an Unsupported error.
- A lost device throws `compushady.DeviceLost` (an `Error` with `reason` and `report`) from every
  later call, and `device.isLost` is true. A browser has no `COMPUSHADY_BREADCRUMBS`: pass
  `breadcrumbs: true` to the first `await compushady.init({ breadcrumbs: true })` for the current
  device, or call `await compushady.requestDevice({ breadcrumbs: true })` for a new device (not
  made current; `setCurrentDevice` makes it so). Their losses carry a `report`: `{list, openGroups, lastCompleted, faultAddress, faultResources,
  details}`, with the label of the list that was running. Without breadcrumbs `report` is `null`.

## Building

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <the wasm-bindgen version in Cargo.lock>
npm run build      # or: node build.mjs [--debug]
```

The output goes to `dist/`. `test/index.html` runs the test suite and `examples/mandelbrot.html`
animates a compute shader on a canvas; `examples/mandelbrot_wasm.html` is a single page that
explores the set with drag and wheel. Serve this
directory over HTTP (for example `python -m http.server -d js`; ES modules do not load from
`file://`) and open them in a WebGPU capable browser.
`python scripts/test_web.py --layer js` runs the test page in headless Chrome instead (see
`Build.md`, "Browser tests").
