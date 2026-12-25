# compushady::onnx — design

Date: 2026-12-22. Status: approved design; the eight steps of the build order are
implemented.

## Goal

Run ONNX vision models on any GPU compushady drives, on the same device as the rest of the
application, so a decoded video frame or a render target can feed a model (and a model's output
can feed a rasterizer) without going through the CPU.

It is not an attempt to beat vendor inference libraries. The bar is "fast enough for real-time
vision models, on every backend, with no extra install".

## Evidence from the spike

A throwaway Python script (`onnx-spike/onnx_spike.py`, not committed) generated one HLSL compute
shader per node and recorded the network in a reusable command list. On an RX 6650 XT (Vulkan,
RADV), batch 1, 224x224, with another job loading the machine:

| Model | GPU only | upload + run + readback | onnxruntime CPU (i7-8700) |
|---|---|---|---|
| SqueezeNet 1.1 | 1.1 ms | 1.4 ms | 1.9 ms |
| MobileNetV2 | 2.6 ms | 3.3 ms | 3.0 ms |
| ResNet-50 | 10-12 ms | 11.5 ms | 40-65 ms |

Outputs matched onnxruntime to about 1e-5 with identical top-5. Naive convolution (one thread per
output value, no fusion) gave 17 ms for ResNet-50; computing four output channels per thread and
folding BatchNormalization, Relu and Clip into the convolution gave the numbers above. Depthwise
convolutions stayed naive. (Step 6 measured each dispatch: they were 6% of MobileNetV2 on that card,
not what held it back. Threads that waited for one value before asking for the next were.) compushady
itself needed no changes. Not measured: GPU runtimes (onnxruntime GPU providers, TensorRT, ncnn),
other backends, memory use.

## Scope of the first version

In:

- Static-shape, 32-bit float convolutional models: classification (SqueezeNet 1.1, MobileNetV2,
  ResNet-50) and detection/segmentation (a YOLO-class detector and its segmentation variant).
- Every backend with compute: Vulkan, D3D12, Metal, WebGPU.
- Inputs and outputs as compushady Buffers, plus texture helpers.

Out:

- Half floats and int8-quantized models.
- Dynamic shapes and control flow (`If`, `Loop`, `Scan`).
- Transformers (MatMul-heavy models, LayerNormalization, attention).
- `NonMaxSuppression` on the GPU: models are exported without it and the step stays on the CPU.
- Weights in external data files.
- Any CPU fallback for unsupported operators.
- WebGL2 (no compute there).

## Decisions

- **A module, not a crate.** Feature `onnx = ["naga"]` of the compushady crate, module
  `compushady::onnx`, Python `compushady.onnx`, and the same surface in the wasm package. On by
  default in `compushady-capi`: it adds no dependency beyond naga.
- **Graph compiler.** The model is compiled for fixed shapes: passes over our own graph, then one
  generated shader per node with the shapes baked in, cached by source, recorded once into a
  reusable command list. A new input size means a new `Session`. Rejected: a fixed library of
  generic shaders (slower loops, fusion becomes a set of variants) and an execution provider inside
  Microsoft's onnxruntime (C++ plugin interface, no browser, no Rust module).
- **WGSL through naga**, as the html painter does: one generator for every backend. Vulkan needs
  nothing else; on D3D12 naga's HLSL still goes through DXC, and on Metal its SPIR-V through
  SPIRV-Cross, so a build without the default features needs `dxc` or `spirv-cross` there.
- **A seam for shadewire.** Shader emission sits behind one internal boundary (`kernels`).
  Shadewire's material IR does not fit (per-pixel expressions, no arrays, loops or buffers) and its
  shader syntax tree has no storage buffers, arrays or compute entry points today. When it gains
  them, a shadewire emitter can replace `kernels` without touching the passes.
- **Tensors** are 32-bit floats, or signed 32-bit integers for int32 and int64 (step 8), in plain
  Buffers, in ONNX's own order (NCHW for images), index `((n * C + c) * H + y) * W + x`.
- **No protobuf dependency.** A small hand-written reader for the part of the ONNX format we use.

## Public API

Rust:

```rust
let model = onnx::Model::load(bytes)?;          // parse only, no GPU
model.inputs();                                 // names, element types, shapes (free dimensions named)
model.outputs();
model.operators();                              // operator, opset, count

let session = onnx::Session::new(
    &device,
    &model,
    onnx::Options::default().shape("images", [1, 3, 640, 640]),
)?;

let input = session.input("images")?;           // Tensor: buffer(), shape(), element_type()
let output = session.output("output0")?;
session.run()?;                                 // waits; run_submit() returns a Fence
session.record(&mut command_list)?;             // or record into the caller's list
```

- `Model` owns the parsed graph and the weights and is independent of any device.
- `Session` owns the buffers, the pipelines and a recorded list. `run_submit` submits that
  list and returns a `Fence`, `run` also waits (as `dispatch` and `dispatch_submit` do);
  `record` appends the same dispatches to a caller's `CommandList`, between the caller's own
  passes.
- Inputs and outputs are ordinary default-heap Buffers: the caller copies into and out of them, or
  binds them to its own pipelines.

Texture helpers, each one compute pass the caller records before or after the model:

- `onnx::TextureToTensor`: a `Texture2D` into an input tensor, with resize (stretch or letterbox),
  mean and standard deviation per channel, and channel order (RGB or BGR). NV12 and P010 pictures of
  the video decoder are converted to RGB; sRGB textures give their stored values. It tells where the
  picture is in the input, to take a detector's boxes back to it.
- `onnx::TensorToTexture`: a 1-, 3- or 4-channel tensor into a `Texture2D`, with scale and offset.

Python mirrors it: `Model(path_or_bytes)`, `Session(model, shapes={...}, device=None)`,
`session.inputs["images"].buffer`, `.shape`, `.element_type`, `session.run()`,
`session.run_submit()`, `session.record(command_list)`, and `session.run_numpy({"images": array}) ->
{"output0": array}` as a convenience that stages through upload and readback buffers. Python sources
stay 3.6-compatible; the C API follows the `compushady_html_*` pattern as `compushady_onnx_*`.

## Units

| Unit | Does | Depends on | GPU |
|---|---|---|---|
| `proto` | Reads `ModelProto`, `GraphProto`, `NodeProto`, `AttributeProto`, `TensorProto` (typed fields and `raw_data`), `ValueInfoProto` | — | no |
| `graph` | Our representation: values (name, element type, shape, optional constant data) and nodes (operator enum with typed attributes); lowering from `proto` with opset checks | `proto` | no |
| `passes` | Shape inference; constant folding, including shape arithmetic; BatchNormalization folded into the convolution's weights; activations fused into Conv and Add; Reshape-like nodes as aliases; liveness-based buffer reuse | `graph` | no |
| `kernels` | The seam: from a node and its shapes to WGSL source, bindings and dispatch counts; one file per operator family | `graph` | no |
| `session` | Compiles kernels (cached by source), allocates buffers, uploads weights, records the list | all, compushady core | yes |
| `image` | The two texture helpers | compushady core | yes |

`passes` and `kernels` are pure functions over the graph, so they are tested without a device.

Kernel families: convolution (general, four output channels per thread; depthwise; transposed),
pooling, elementwise (a fused expression chain with broadcasting; Where), copy (Concat, Split,
Slice, Transpose, Expand, Gather), pad, resize, matrix (Gemm, MatMul, Einsum), reduction (Softmax,
ReduceMean, ReduceMax, ReduceL2, GlobalAveragePool).

## Operators

Classification: Conv, MaxPool, AveragePool, GlobalAveragePool, Gemm, Add, Relu, Clip, Concat,
BatchNormalization, Reshape, Flatten, Dropout, Identity, Softmax.

Detection and segmentation: ConvTranspose, Resize (nearest, linear), Sigmoid, HardSigmoid,
HardSwish, LeakyRelu, Tanh, Mul, Sub, Div, Pow, Sqrt, Exp, MatMul, Split, Slice, Transpose,
Expand, Squeeze, Unsqueeze, ReduceMean.

Audio and attention networks (step 7): Conv and ConvTranspose of one dimension, Pad (constant, edge,
reflect), Max, Min, Where, Log, Erf, Reciprocal, Softplus, ReduceMax, ReduceL2, and Gather of a
computed tensor by evenly spaced indices, which is a view like a Slice.

Integers (step 8): Mod, Einsum of one or two inputs (summing at most 8 dimensions that cannot be
joined), Gather by indices that are read on the GPU, and Cast between floats and integers. int32 and
int64 are both i32 on the GPU, as WGSL has nothing wider: an integer constant that does not fit is
an error where the GPU would read it, and the GPU's arithmetic wraps. `Tensor` says which type it
holds, in every language. The arithmetic operators (but Pow), Where, Concat, Gather and the views
take integers; an operator that takes only floats refuses them, naming the node.

Folded at build time, never run on the GPU: Constant, ConstantOfShape, EyeLike, Shape, Equal, Range,
and the elementwise and data-moving operators (except Pad) whose inputs are all constants. Shape,
EyeLike, Equal and Range are not computed on the GPU at all. The condition of an If must fold too:
the nodes of the branch it takes then stand in its place, and those of the other are dropped.

Opsets 7 to the current one are accepted where the operator's meaning is the same; an attribute
or opset we do not handle is an error, not a guess.

## Errors

- Unsupported operators: `Session::new` fails with the whole list (operator, opset, node names).
- `NonMaxSuppression`: its own message, saying to export the model without it.
- A free dimension with no shape given: an error naming the input and the dimension.
- External data, non-float tensors where floats are required, shapes that do not agree: errors
  naming the node.
- Device limits (buffer size, dispatch counts): checked when the session is built.

## Tests

- `proto`, `graph`, `passes`, `kernels`: unit tests with small hand-built models, no GPU. Kernel
  sources are validated by naga in these tests.
- Per operator: the ONNX project's conformance cases for the supported operators, written from
  the `onnx` package by a script into a git-ignored directory and run on each backend. They came
  with step 2, beside the tests that compare operators with results computed in the tests.
- Whole models: outputs compared with references produced once by onnxruntime (a script writes
  them); models are downloaded by the script, not committed, and the tests skip when absent. A model
  that cannot be downloaded is tested from a directory of one's own (`COMPUSHADY_ONNX_OWN`).
- Machines: GPU runs on the Linux AMD box and the Mac; D3D12 locally on WARP only.
- Speed: a benchmark example prints per-model timings; ResNet-50 should stay near the 4.7 ms
  of step 6 on the RX 6650 XT (the spike took 10-12 ms).

## Build order

1. Rust core with the classification operators, end to end, against the three spike models.
2. Detection and segmentation operators, with the YOLO-class test models.
3. Texture helpers.
4. C API and Python module.
5. wasm and JS package.
6. Buffer reuse and depthwise-convolution tuning, which became the tuning of convolutions with
   small kernels and of Gemm.
7. The operators of audio and attention networks, one-dimensional convolutions among them, with
   fixed shapes.
8. Integer tensors, with Mod, Einsum and Gather by computed indices.

Each step lands on its own and leaves main working.

## Later

Four channels side by side in memory (NC4HW4), which may suit 1x1 convolutions better (not tried);
Concat and Split without copies; half floats, int8-quantized models, input
sizes that change without a rebuild, a shadewire emitter behind `kernels`.
