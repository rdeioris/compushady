# compushady::onnx and the whole ONNX test suite — design

Date: 2026-12-26. Status: approved. It extends `2026-12-22-onnx-design.md`, which
ruled out a CPU fallback for its first version. This design adds one.

## Goal

Pass the ONNX project's own test suite, unmodified, on every platform. Operators the GPU cannot
run, or that we have not written for it yet, run on the CPU. Models that fit the GPU today keep
running there exactly as they do now.

## Where we are

The suite of `onnx` 1.24.0 (opset 29):

| | Cases |
|---|---|
| Operator cases, of which 653 spell an operator out as simpler ones | 2228 |
| Simple models | 23 |
| Real models (downloaded) | 9 |
| **Total** | **2260** |

We pass 304. `scripts/onnx_conformance.py` picks 392 cases and changes them: it turns shapes, axes
and bounds into constants, and drops outputs we do not compute. The test skips expected values that
are not finite. So 304 is not yet a score on the real suite.

What the operator cases need:

| | Cases |
|---|---|
| Only float, int32, int64 and bool | 1553 |
| Also other numbers: double, float16, bfloat16, 8-, 16- and unsigned integers, 2- and 4-bit integers, the float8 kinds | 620 |
| Also strings, sequences or optional values | 55 |

These overlap with the rows above: 151 operators are missing, 81 cases have control flow, 10 expect
random numbers, 104 have empty tensors, 26 expect infinities or NaNs, and 26 use ONNX's other domains
(`ai.onnx.ml`, `ai.onnx.preview`, `ai.onnx.preview.training`).

## Decisions

### A new type, `Runner`; `Session` stays as it is

`Session` promises fixed shapes, one GPU buffer per tensor, and `record` into the caller's command
list. None of that can hold when a node runs on the CPU, or when a size is known only halfway
through a run. So the fallback is a second type:

| | `Session` (today) | `Runner` (new) |
|---|---|---|
| Runs | on the GPU only | on the GPU where it can, else on the CPU |
| An operator it lacks | an error that lists it | runs on the CPU, and the report says so |
| Shapes | fixed when it is built | taken from the inputs of each run |
| Inputs and outputs | GPU buffers | values: any type, sequences, optionals |
| Recorded among other GPU work | yes | no |

Nobody gets a slow CPU path without asking for one.

Rejected: an option on `Session` (half of its methods would fail when it is on), and wrapping
onnxruntime for the CPU part (a large C++ dependency, and a second set of rules).

### The CPU side is complete; the GPU side is an optimisation

Every operator gets a CPU version, for every type ONNX allows it. That is what makes the suite
reachable, and it is the reference that GPU kernels are tested against. A `Runner` made without a
device runs on the CPU alone.

CPU kernels are plain Rust loops, written for correctness, with no threads or SIMD in this design.

### Big operators are rewritten as small ones

Many big operators are defined by ONNX as graphs of simpler ones. We rewrite seven of them that way in
our own graph, when the model is read: Attention, RotaryEmbedding, LayerNormalization,
RMSNormalization, InstanceNormalization, GroupNormalization and MeanVarianceNormalization. They work
on the CPU and, as the simpler operators have kernels, on the GPU too, with no kernel of their own.

The others are one CPU function each: the losses, the windows, LpNormalization, LRN, AffineGrid,
GeGLU, SwiGLU, LinearAttention, CausalConvWithState and GroupedMatMul, and since part 1 Gelu, Swish and
the like. They are used in training, run once, or have no kernels for their parts. On the CPU one
function is shorter and faster than a graph.

- The masks of an Attention are made on the CPU, by a node of our own that no file can name. So an
  Attention with a mask is followed by an island, or has one on each side, where there is work enough
  for one. Its line in the report is always `Cpu`, with "its masks are made on the CPU" unless a part
  before them stayed on the CPU for a reason of its own, such as too little work.
- The normalisations subtract the mean twice, except RMSNormalization, which has none. A mean in 32
  bits is off by a rounding, and numbers that are all the same became up to 1 on the GPU instead of
  0. What that costs is below, under "Speed".
- They take each mean in two steps, over the last dimension and then over the one before it. Not a
  LayerNormalization or RMSNormalization whose axis is -1, and not a MeanVarianceNormalization:
  its epsilon is so small that the second rounding shows in numbers that are all the same. One thread
  of the GPU walks at most 1048576 values, and a channel of 1080x1920 has more. It is faster too, as
  more threads share the work.
- InstanceNormalization, MeanVarianceNormalization and, before operator set 21, GroupNormalization
  compute in 32 bits what is given in 16, or the square of 300 would be infinite. The others have
  `stash_type` for that.

## How a run works

1. `Runner::new` reads the model, puts the bodies of model-local functions in place of their calls,
   rewrites the big operators, and marks each node: *GPU candidate* (operator and types that
   `Session` knows) or *CPU*.
2. `run` takes the inputs, so every shape is known. It walks the nodes in order, on real values.
3. A stretch of neighbouring GPU candidates is an **island**. When the run reaches one, its input
   shapes are known, and the inputs that `Session` needs as constants (axes, shapes, bounds) are
   values we hold. The island is compiled as a small `Session` with those built in.
4. Compiled islands are kept, by input shapes and built-in values, so a second run of the same sizes
   compiles nothing. An island that keeps missing the cache (8 times in a row) stays on the CPU,
   because compiling costs far more than it saves.
5. If `Session` refuses a node of an island, that node becomes CPU and the island is split there.
6. A value is copied between CPU and GPU only when the other side reads it, and at most once.
7. `If`, `Loop`, `Scan` and `SequenceMap` run their bodies the same way, and may see values of the
   graph around them. A pass of a loop counts as a run: islands go back after it, but for
   those whose values the next pass still reads. So the first passes compile up to three copies of a
   body, or more for a loop inside of another, each with its own weights, and later passes and runs of
   the same shapes compile nothing. States stay on the GPU from pass to pass. What is stacked is read
   back in each pass. So is what the body computes its condition from, also if the node has no
   condition input: a condition is computed on the CPU.

**Where the GPU's answer may differ, the CPU is used.** int64 values go to the GPU only through
operators that move data, and only if they fit 32 bits; int64 arithmetic stays on the CPU.

**Not strict on the GPU:** what a shader does with infinities and NaNs depends on the driver, and an
index the GPU computes that is out of range takes the nearest slice. A `Runner` without a
device gives the strict result.

**AveragePool (decided in step 10): `Session` stays as it is.** For a window over the end that
`ceil_mode` adds, with `count_include_pad`, PyTorch 2.12 and onnxruntime 1.24 give `Session`'s answer,
and the suite of ONNX 1.24 gives the `Runner`'s. A `Runner` keeps every AveragePool with both options
on the CPU, so that its answer does not depend on where it runs.

## API

```rust
let options = onnx::RunnerOptions::default().device(&device);   // step 10; without it, the CPU
let runner = onnx::Runner::new(&model, options)?;
let images = onnx::Array::new(&[1, 3, 224, 224], &pixels)?;
let outputs = runner.run(&[("images", images.into())])?;        // names and values
for node in runner.report() { /* operator, name, Place::Gpu or Place::Cpu, why */ }
```

- `RunnerOptions::gpu_work(n)` is the least work, in multiplications or moved elements, for which an
  island goes to the GPU: 2^18 unless given. The suite gives 0, or its small cases would never get
  there.
- `RunnerOptions::memory(bytes)` limits the values of a run. An island goes to the GPU only while its
  buffers fit in what is left, and else runs on the CPU. The values made after it do not count those
  buffers, or a run could fail with a device that succeeds without one: values and buffers together
  can take up to about twice the limit. The weights on the GPU and what stays compiled come on top.
- `RunnerOptions::passes(most)` limits the passes of all loops of a run together, 2^24 unless given.
  `RunnerOptions::time(duration)` limits its time, and is off unless given: with a default, slow
  computers would fail where fast ones pass. Neither can be set from JavaScript, Python or C yet.
- `Value` is an `Array` (type, shape, elements), a sequence of values, or nothing (an empty optional).
  Strings are arrays of strings.
- Browsers cannot block, so there the run is asynchronous: `await runner.run({...})`. Inside, a run
  is a state machine that stops when it needs a readback. Native code waits, JavaScript awaits.
- Python: `Runner(model, device=None).run({"images": array})`, with numpy arrays,
  lists for sequences and `None` for an empty optional. Python has no numpy type for the smallest
  number types: those come as `Value` objects with their raw bytes. Sources stay 3.6-compatible.
- C: `compushady_onnx_runner_*` and `compushady_onnx_value_*`.

## Units

| Unit | Does | GPU |
|---|---|---|
| `value` | Tensors of every type, sequences, optionals; conversions between number types | no |
| `rewrite` | Function bodies in place of calls; big operators as small ones | no |
| `cpu` | One function for each operator, one file per family | no |
| `runner` | Walks the graph, finds and caches islands, moves values, reports | yes |

`graph`, `passes`, `kernels` and `session` change only to add GPU operators. `proto` learns the
types, functions and external data it skips today.

## Tests

- A new script writes the suite **unmodified**: the model, every input and every expected output, in
  one simple file format for all types. Rust, Python and the browser read the same files.
- Compared as ONNX's own runner does: same type, same shape, each case's own tolerances, and NaN and
  infinity equal to themselves.
- Every case runs twice: CPU only, and with the GPU allowed. Results are counted apart:
  *passes on the CPU*, *passes with the GPU allowed*, *of which with every node on the GPU*. The
  third number keeps the fallback from hiding missing kernels.
- One list in the repository holds the cases that do not pass, each with its reason. A case on it
  that starts to pass fails the test, as now. The project is done when the list holds only cases
  that cannot be compared.
- Today's `Session` tests and its 392 cases stay as they are.

**Cases that cannot be compared:** the 6 Bernoulli cases and 4 of Dropout in training expect random
numbers. We check their type and shape and list them. Lossy images may add to them (see the risks).

## Steps

Each is planned, reviewed and merged on its own, and leaves `main` working.

| Step | Adds | Aims at |
|---|---|---|
| 9 | The unmodified suite; `value`, `cpu` for the 57 operators, a CPU-only `Runner`; first honest score | the score |
| 10 | GPU islands: cache, copies, report; the browser's asynchronous run | same score with the GPU |
| 11 | The other operators for float, int32, int64 and bool, with the rewrites, empty tensors, `If`, `Loop` and `Scan` | most of 1553 |
| 12 | The other number types, and the quantized operators | most of 620 |
| 13 | Strings, sequences, optionals, and the `ml`, preview and training domains | 55 and the rest |
| 14 | Python, C and JavaScript for `Runner`; the 9 real models | the whole list |
| 15 | GPU kernels for the operators that real models use most (done: batches over 1 in convolutions and pools, and 48 small operators) | the third number |

Step 11 is by far the largest and is split into several plans by family:

| Part | Adds | Cases that pass after it |
|---|---|---|
| 1 | 63 small operators: comparisons, booleans, bits, activations, reductions, running totals (done) | 1288 |
| 2 | Moving data by index: GatherElements, GatherND, the Scatters, TopK, Unique, NonZero, OneHot, Tile, Trilu, Compress and the like (done) | 1404 |
| 3 | Big operators (Attention, the normalisations, the losses, RotaryEmbedding, the windows), seven of them rewritten as small ones, and model-local functions (done) | 1747 |
| 4 | Loop, Scan, SequenceMap, an If inside of an If, and limits on the passes and the time of a run (done) | 1802 |
| 5 | What needs loops of its own: GridSample, NonMaxSuppression, DFT and STFT, RNN, GRU and LSTM, the other pools, RoiAlign, DeformConv | up to 1905 |

Parts 1 to 4 are done and their scores measured. Part 3 was to pass up to 1757: 4 of AffineGrid had an
If inside of an If and pass since part 4, and 6 of Attention in 16-bit floats are off by one step of
such a float, as their forms spelled out are, and wait for step 12. Part 5 counts the cases whose
operators we would then all have; some will stay open for their number types until step 12.

Passing the suite and being fast are separate: after step 14 the suite passes, and step 15 onwards
moves work to the GPU.

What step 10 leaves:

- A Resize to the nearest runs on the CPU where places in 32-bit floats, as `Session` has them, pick
  other elements than places in 64-bit floats. To send it to the GPU the two must agree on one.
- After a run with an unusual shape, small pieces of work may stay on the CPU in later runs. An
  island that ended at a node `Session` refused for its shape is kept as it is: with other shapes
  that node is tried alone, not joined to the nodes before it, and each part may be too little work.
- In a browser a run without enough GPU memory is not done again on the CPU. The browser tells of it
  after the work was submitted: the JavaScript module rejects the run, and in Rust the error is in
  `Device::debug_messages`.

What part 3 of step 11 leaves for step 15:

- The masks of an Attention inside of the island, so that it is not cut in two there.
- Kernels of Gelu and Swish, which stand between the MatMul of most transformers (done).

What part 4 of step 11 leaves for step 15:

- 144 of the 209 operators of ONNX 1.24 had no GPU version before this part: 92 ran only on the CPU,
  and 52 were not done at all. Loop, Scan and SequenceMap leave 49 not done.
- A Slice whose bounds come from the number of the pass, inside the island: they are constants of a
  session, so every pass has others, and after 8 of them the nodes around it run on the CPU too. A
  Gather with that number as its index needs no new set and is inside already.
- The condition of a loop without reading back what it is computed from in every pass.

What it leaves open besides:

- The time limit does not stop an operator inside whose work is in proportion to its data. With 4 GiB
  of values one such node can go on for seconds after the limit. Work of the device is waited for too.

Step 15 has since given 48 of the operators that ran only on the CPU a GPU version: functions of one
number, comparisons and booleans, Sum, Mean, PRelu, most reductions, ArgMax, ArgMin and LogSoftmax.
96 operators have none now: 47 run only on the CPU and 49 are not done. Of the 1802 cases that pass,
those with every node on the GPU went from 324 to 692. What is left needs kernels of its own, and is
the next part of step 15: the masks of an Attention, Tile, Trilu, DepthToSpace, CumSum,
GatherElements, ScatterElements, ScatterND, TopK and the others by index.

Six layers of MatMul, the operator, MatMul, for 128 tokens, milliseconds a run, the median of 15
runs, two rounds. Before, the operator ran on the CPU and cut the model into pieces.

| Between the MatMuls | Apple M2 Pro, before | after | RX 6650 XT, before | after |
|---|---|---|---|---|
| Gelu, 256 wide | 7.59, 5.27 | 2.17, 1.04 | 10.43, 10.61 | 1.35, 1.53 |
| Gelu, 768 wide | 20.38, 20.25 | 8.71, 8.71 | 42.84, 42.84 | 6.26, 6.44 |
| Less and Where, 768 wide | 21.21, 21.42 | 8.66, 8.57 | 31.28, 31.00 | 6.43, 6.42 |
| ReduceSum and Sub, 768 wide | 12.18, 12.11 | 8.86, 8.76 | 17.72, 15.47 | 9.08, 9.10 |

The older operators stayed as they were: on the RX 6650 XT, 12 layers of 64x160x160, medians of 7
rounds in turn, before and after: Conv and Relu 7.92, 7.83; pointwise Conv and Relu 6.02, 5.95;
MaxPool 5.22, 5.23; Transpose and Add 5.05, 5.06; pointwise Conv and SiLU 6.02, 6.07. Their WGSL is
the same text, but for one line of x * Sigmoid(x).

## Costs and risks

- **Size.** The suite needs about 150 more operators, of which step 11 has added 105 so far. The browser
  file grows for everyone who loads `./onnx`; step 9 measures by how much, and the CPU part can be its own Cargo feature
  (`onnx-cpu`, on by default) if that matters. Measured after step 10, against a `main` that exports no
  `Runner` to JavaScript: 3,391,149 to 3,723,160 bytes, with gzip 1,139,245 to 1,261,113 (11% more),
  without `wasm-opt`. That is the CPU operators and the islands together.
  The small operators of step 11 (part 1) take it from 3,726,216 to 3,769,110 bytes, with gzip -9
  from 1,262,175 to 1,279,368 (1.4% more), measured the same way against 153713a.
  The operators by index (part 2) take it from 3,769,110 to 3,844,128 bytes, with gzip -9 from
  1,279,368 to 1,304,721 (2.0% more), measured the same way against d01a8ad.
  The big operators and the functions (part 3) take it from 3,844,163 to 3,986,020 bytes, with gzip -9
  from 1,304,732 to 1,358,297 (4.1% more), measured the same way against 2674326.
  The loops and the limits (part 4) take it from 3,989,193 to 4,045,160 bytes, with gzip -9
  from 1,360,304 to 1,384,227 (1.8% more), measured the same way against 27c82ec.
  The 48 small operators of step 15 take it from 4,049,853 to 4,087,744 bytes, with gzip -9 from
  1,386,646 to 1,394,691 (0.6% more), measured the same way against 7e87d5c.
- **Speed.** A model that jumps between CPU and GPU can be slower than either alone. The report
  shows where. Very small islands stay on the CPU: step 10 measured where the GPU starts to win and
  set `gpu_work` by it.
  What rewriting is worth (part 3 of step 11): 4 blocks of LayerNormalization, three MatMul, causal
  Attention, Add and RMSNormalization, length 256, width 512, 8 heads, one batch. Release build,
  milliseconds a run with the copies to the GPU and back, the median of 20 runs after the first, and
  of three such medians, but one for the CPU. Other work kept the processor of the Linux box, which
  has the first two cards, busy: its CPU times went down to half of these in some runs.

  | | RX 6650 XT | GTX 1070 Ti | Apple M2 Pro |
  |---|---|---|---|
  | CPU alone | 2879 | 2942 | 734 |
  | With the device | 9.08 | 6.41 | 5.26 |
  | The same model written in small operators, on the commit before (9b92ad6), with the device | 7.86 | 7.10 | 5.17 |
  | With the device, the mean subtracted once | 8.57 | 6.27 | 5.19 |

  So the rewritten model is about as fast as one that an exporter has spelled out: 16% slower on the
  RX 6650 XT, 10% faster on the GTX 1070 Ti, 2% slower on the M2 Pro. The spelled-out one has its
  mask as a constant and is one island; ours is five, with four masks made on the CPU.

  The second mean matters where there is little else. Eight normalisations in a row, once and twice:

  | | RX 6650 XT | GTX 1070 Ti | Apple M2 Pro |
  |---|---|---|---|
  | LayerNormalization of 1x256x512 | 3.22, 3.83 | 1.75, 2.10 | 0.66, 0.79 |
  | InstanceNormalization of 1x32x256x256 | 87.6, 152.7 | 41.2, 59.1 | 28.1, 40.9 |

  Those were with each mean in one step. With two steps, measured later in the same way, before
  (a55f22b) and after:

  | | RX 6650 XT | GTX 1070 Ti | Apple M2 Pro |
  |---|---|---|---|
  | 8 InstanceNormalization of 1x32x256x256 | 152.5, 37.8 | 59.4, 13.9 | 52.5, 4.8 |
  | The 4 blocks, whose means are over the last axis and stay as they were | 9.0, 9.1 | 6.4, 6.3 | 6.2, 6.1 |

  So with two means in two steps each it is faster than it was with one mean in one step.

  What a loop costs (part 4 of step 11): 100 passes of a Loop over a square matrix. Each pass
  multiplies the state by a matrix (MatMul), adds another one from around the loop, and gives the sum
  of each row (ReduceSum) as an output of the pass. Release build, milliseconds a pass, the best of 5
  runs after the first (`speed` in `tests/onnx_loops.rs`). The first two cards are in one computer:

  | State | CPU | RX 6650 XT | GTX 1070 Ti | CPU of the M2 Pro | Apple M2 Pro |
  |---|---|---|---|---|---|
  | 64x64 | 0.295 | 0.128 | 0.09 | 0.20 | 0.17 |
  | 256x256 | 16.5 | 0.46 | 0.38 | 10 | 0.37 |

  So from 64x64 on the device is faster on all three. A pass with only a scalar Add costs about
  1.6 us on the CPU. Smaller matrices were not measured.
- **Dependencies.** `ImageDecoder` (9 cases) reads seven kinds of file. `utils-image` has PNG, JPEG
  and TIFF; BMP and PNM are small to write; JPEG 2000 and WebP need a decoder each. `RegexFullMatch`
  (3 cases) needs a regular expression engine. Proposed: one optional Cargo feature for all of it,
  off by default and on in the test runs. Decoders of lossy files may also differ slightly from the
  expected pixels: those cases may end up on the list.
- **Downloads.** The 9 real models are not in the package. Step 14 asks before fetching them.
- **Files from elsewhere.** `Loop` lets a small file run for ever, and sizes known only at run time
  let one ask for any amount of memory. `RunnerOptions` has limits on the memory and on the passes of
  loops, with safe defaults. With those a file can still ask for hours, with large nodes in a long
  loop: whoever runs files from elsewhere sets the limit on the time too.
- **The suite moves.** Each ONNX release adds cases. We pin 1.24.0 and move on purpose.
- **What passing does not mean.** The suite does not test every option of every operator, so a full
  score is not a promise that every valid model runs. What the CPU version does not handle must be
  an error, never a wrong answer.
