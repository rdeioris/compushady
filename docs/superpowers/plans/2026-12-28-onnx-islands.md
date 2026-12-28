# compushady::onnx step 10 (a Runner that uses the GPU) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `Runner` a device: it sends to the GPU the stretches of a model that `Session` can run, does the rest on the CPU, passes the same cases of the ONNX suite as without one, and runs in a browser without blocking.

**Architecture:** While a run walks the nodes, it looks for the longest stretch of neighbours that a `Session` may take (an *island*), compiles it for the shapes at hand and keeps it for the next run. A value lives on the CPU, on the GPU or on both, and is copied when the other side reads it. The walk is one `async fn`: `run` blocks inside it and polls it once, `run_async` awaits.

**Tech Stack:** Rust 2024, no new dependencies; wasm-bindgen and plain JavaScript for the browser test.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md`

## Global Constraints

- Where the GPU's answer may differ, the CPU is used. int64 goes to the GPU only through operators that move data, and only if it fits 32 bits. NaN, infinities and an index out of range that the GPU computes are the exceptions the spec allows.
- A model that runs without a device runs with one. A refusal by `Session` is never an error of the run: the CPU does the node.
- `Session`'s results, errors and public API do not change; its tests stay as they are.
- A `Runner` without a device does what it did. `Runner` stays `Send + Sync`, and several threads can run it at once.
- A model file is not trusted: no panic, with a device either. An island takes no more memory than the run has left.
- No new dependencies. Third-party models are never committed.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. Cases: `X:/claude-onnx-cases9`; own models: `X:/claude-onnx-models9`.
- Linux: the Linux box, in its test folder (sources in `src10`, `cases9`, `models9`), `nice` builds with `-j 4`, GPU runs under the lock, once for each of its two cards.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole step was built and run. It is three commits on the local branch `onnx-islands-draft`, on top of `d01c520`. A task starts from its commit, fixes what is listed below, and is done when a reviewer has read the code. The draft has not been reviewed.

| Task | Commit | |
|---|---|---|
| 1 | ba4911b | which node of the file a refusal is about |
| 2 | 2c9fed1 | islands, `RunnerOptions::device`, the report, the suite with a device |
| 4 | fca96df | the browser |

What it showed:

| Suite with a device, every island allowed | Pass | Of which with every node on the GPU |
|---|---|---|
| WARP (D3D12), RX 6650 XT and GTX 1070 Ti (Vulkan) | 524 of 524 | 222 |
| Chrome on SwiftShader, WebGPU | 520 of 520 | 222 |
| Chrome on SwiftShader, WebGL2 | 520 of 520 | 0 |

The browser test leaves out 4 of the 524 cases, which have strings or sequences.

Six real models of classification and detection run with every node on the GPU and match onnxruntime within 1e-3. Milliseconds, optimised build:

| Model | RX 6650 XT | GTX 1070 Ti | First run (the two cards) | CPU, before |
|---|---|---|---|---|
| mobilenetv2-12 | 2.1 | 2.8 | 121 / 641 | 810 |
| resnet50-v1-12 | 4.8 | 16.5 | 253 / 723 | 6510 |
| squeezenet1.1-7 | 1.9 | 2.7 | 76 / 558 | 590 |
| yolo11n-seg | 10.6 | 31 | 253 / 1731 | 7440 |
| yolo11n | 5.0 | 8.1 | 638 / 1275 | 1310 |
| yolox_nano | 3.5 | 6.1 | 199 / 1070 | 1430 |

- One small island costs 0.2 to 0.3 ms a run, and 2 to 50 ms to compile. A Sigmoid is as fast on the CPU below about 32,000 elements on the AMD card and 65,000 on the NVIDIA one, a MatMul below 200,000 to 400,000 multiplications.
- The browser file grows from 3.39 to 3.70 MB, compressed from 1.15 to 1.26 MB (10%).
- 642 damaged models ran on the CPU and with the device: no panic, no lost device. 3 are errors on the CPU and run on the GPU, because `Session` checks less (a `keepdims` of 127, both forms of Split at once).
- With a batch of 2 every Conv is refused, one after the other: the first run takes 45% longer than the CPU alone (resnet50: 18.8 s instead of 13.0), the next ones as long.

Not covered: Metal, several threads at once, a real GPU in a browser.

## Decisions to know about

- **The least work of an island** is `RunnerOptions::gpu_work`, 2^18 multiplications or moved elements unless given. The suite gives 0, or its small cases would never reach the GPU.
- **AveragePool: `Session` stays as it is.** For a window over the end that `ceil_mode` adds, with `count_include_pad`, PyTorch 2.12 and onnxruntime 1.24 both give `Session`'s answer, and the suite of ONNX 1.24 gives the `Runner`'s. A `Runner` keeps every AveragePool with both options on the CPU, so that its answer does not depend on where it runs.
- **On the CPU though a `Session` takes them:** Div and Mod of integers, and Cast from floats to integers: they may differ at the edges.
- **What is compiled in.** Weights and constants of the file always. Values computed in the run only where `Session` needs a constant (shapes, axes, bounds, conditions), up to 1024 elements; they are part of the cache's key.
- **The cache** keeps 4 compiled islands for one first node, the last used. After 8 runs in a row that found none, that place stays on the CPU.
- **An island in use is taken out of the cache** and comes back when the run ends. A second thread compiles its own, so nobody waits.
- **`report()`** tells of the last run that ended: each node with `Place::Gpu`, `Place::Cpu` and why, or `Place::Nowhere` for a branch not taken. A node whose value was known when its island was compiled counts as on the GPU.
- **A broken model** may be an error on the CPU and run with a device. The other way round is a bug.
- **JavaScript has no public `Runner` yet** (step 14). The browser test uses the module of wasm-bindgen directly.
- **Not in this step:** Conv with a batch over 1 on the GPU (step 15; it is why such models gain nothing today), a time limit (step 11).

---

### Task 1: Which node a refusal is about

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`, `crates/compushady/src/onnx/passes/{shapes,fold,einsum}.rs`, `crates/compushady/src/onnx/session.rs`

**Interfaces:**
- Produces: `graph::Node::source: usize` (the place in the file's node list; for the nodes of a branch, that of the If); `graph::Graph::at: Cell<Option<usize>>` (the `source` of the node a pass was at when it failed); `graph::lower_at(&ModelProto, &Cell<Option<usize>>) -> Result<Graph>`; `Session::compile(&Device, &graph::Graph, &[ValueId]) -> Result<Session>`.

- [ ] **Step 1: Apply the draft**: `git cherry-pick ba4911b`
- [ ] **Step 2: Fix `Session::compile`**: the check of `capabilities().compute` moves into it from `Session::new`, so that an island on a device without compute shaders is refused with that reason and not by its first pipeline.
- [ ] **Step 3: Test**, in `graph.rs`:

```rust
#[test]
fn a_refusal_knows_its_node() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 2]).output("y", &[1, 2]);
    b.floats("c", &[1], &[1.0]);
    b.node("Relu", &["x"], &["a"], &[]);
    b.node("Softplus", &["a", "a"], &["y"], &[]);
    let at = Cell::new(None);
    let file = b.build();
    assert!(lower_at(&parse_model(&file).unwrap(), &at).is_err());
    assert_eq!(at.get(), Some(1));
}
```

and one like it in `passes/shapes.rs` for a node that `prepare` refuses (a Conv of batch 2 after a Relu: `graph.at` is `Some(1)`), one for a second part of a Split, and one for a node of a branch (the place of the If).

- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --lib onnx::`, then on WARP `--test onnx` (69 pass). The 392 older cases (`onnx_conformance`) are on the Linux box and run in Task 3. Format, commit.

### Task 2: Islands

**Files:**
- Create: `crates/compushady/src/onnx/islands.rs`
- Modify: `crates/compushady/src/onnx/{runner,mod,proto}.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: Task 1.
- Produces, public: `RunnerOptions::device(&Device)`, `RunnerOptions::gpu_work(u64)`, `Runner::run_async(&[(&str, Value)])`, `Runner::report() -> Vec<NodeReport>`, `NodeReport { name, operator, place, why }`, `Place { Cpu, Gpu, Nowhere }`. `Runner::run` does not exist on wasm32.
- Produces, inside: `islands::{Islands, Gpu, Island, Slot}`; `Gpu::island(&Graph, start, &Scope, &Room) -> Result<Island>`; `Gpu::fetch(impl Iterator<Item = &Slot>)`, async.

- [ ] **Step 1: Apply the draft**: `git cherry-pick 2c9fed1`. Remove `speeds` and `refusals` from `onnx_suite.rs`: they printed the numbers above. Keep `suite_on_the_gpu` and `damaged_on_the_gpu`.
- [ ] **Step 2: Fix what the draft leaves open**, each with a test that fails before it:

| What | Now | Wanted |
|---|---|---|
| Length of a stretch | to the end of the model, looked for again after every refused node, in every run: quadratic | at most 1024 nodes |
| Memory of a kept island | asked for when it is compiled only | asked for in every run; one that does not fit runs on the CPU |
| Idle islands of one entry | one for each thread there ever was | at most 2 |
| `Gpu::drop` after a panic | `lock().unwrap()` panics again and aborts | a poisoned lock is taken as it is |
| Known values in `compile` | each looked for in the list of all values | a map by name |
| Work of a Product (Einsum) and of a Block (reductions) | the size of the largest tensor | times what each output sums |

- [ ] **Step 3: Tests in `runner.rs` that need no device**: `report()` before a run is all `Nowhere`; after a run without a device all `Cpu` with the reason; of an If the nodes of the other branch stay `Nowhere`; `run_async` gives what `run` gives.
- [ ] **Step 4: Tests in a new `tests/onnx_runner.rs`**, on `debug_common::devices()`, with `gpu_work(0)`:
  - GPU, CPU, GPU: Relu, Cast to int32, Cast to float, Sigmoid; the first Cast is on the CPU. Places as expected, numbers as without a device.
  - The second run of the same shapes compiles nothing, a run of other shapes does: count with a `#[doc(hidden)] Runner::compiled() -> u64`.
  - Nine runs of nine shapes, then a tenth: `why` says that its shapes change.
  - int64 through Transpose with 2^31 in it: right, on the CPU. With small numbers: right, on the GPU, and the output is int64.
  - An input read only for its Shape is of type double; an output of the model is an input of it; one value is two outputs; an empty tensor.
  - The two branches of an If, each with an island that reads a GPU value from outside.
  - AveragePool with `ceil_mode` and `count_include_pad` on the CPU.
  - 4 threads with 20 runs each on one `Runner`: every output right.
  - A memory limit that the CPU's values fit and an island's buffers do not: the run succeeds on the CPU.
  - The default `gpu_work` leaves a Relu of 16 elements on the CPU, and `why` says so.
- [ ] **Step 5: The suite.** `suite_on_the_gpu` compares with two constants: every case that passes on the CPU passes, and `ON_THE_GPU: usize = 222` is exact on a device with compute shaders. `damaged_on_the_gpu`: 4 changes for each case, at least 200 on the GPU, no panic; where both run the numbers agree; an error only with the device fails the test.
- [ ] **Step 6: Run** on WARP `--test onnx_runner`, `--test onnx_suite`, `--test onnx`, `--test onnx_image` and `--lib onnx::`. Format, commit.

### Task 3: Real GPUs

**Files:**
- Modify: `crates/compushady/tests/onnx_models.rs`, what the runs show to be wrong

- [ ] **Step 1: A test `models_in_a_runner`** in `onnx_models.rs`, for the models `COMPUSHADY_ONNX_MODELS` names: a `Runner` with the device gives the expected outputs, and every node is on the GPU. It prints the first and the median run beside those of a `Session` of the same model.
- [ ] **Step 2: Linux**, both cards, under the lock: `onnx_runner`, `onnx_suite`, `onnx_models`, `onnx` and `onnx_conformance` (cases in `cases8`), with validation layers where the box runs them.
- [ ] **Step 3: Mac**: the same on Metal, not covered by the draft. A difference there is a bug to fix or an operator to keep on the CPU, never a wider tolerance.
- [ ] **Step 4: Compare with a `Session`.** The median run of a `Runner`, copies included, takes at most 1 ms more than writing, running and reading a `Session` of the same model. If not, find where it goes.
- [ ] **Step 5:** Format, commit.

### Task 4: The browser

**Files:**
- Modify: `crates/compushady-wasm/src/onnx.rs`, `js/test/{index.html,tests.js,onnx_tests.js}`, `scripts/test_web.py`

**Interfaces:**
- Consumes: `Runner::run_async`, `report`.
- Produces: `OnnxRunner(model)`, `OnnxRunner.onDevice(model, device, gpuWork?)`, `run(values) -> Promise<OnnxValues>`, `report()`; `OnnxValues.add(name, type, shape, bytes)`, `all()`; `test_web.py --onnx-suite DIR`.

- [ ] **Step 1: Apply the draft**: `git cherry-pick fca96df`
- [ ] **Step 2: Upload buffers of weights.** `OnnxSession::new` submits an empty list with a fence so that they go when the copies end. An island needs the same.
- [ ] **Step 3: Tests** in `onnx_tests.js`: two runs of one runner started together (`Promise.all`) are both right; an error of a run rejects its promise and the next run works; `requestAnimationFrame` fires during a run of an island on the GPU.
- [ ] **Step 4: The suite test** says the numbers it expects: 520 and 520, 222 whole on WebGPU; on WebGL2, 520 and 520, and `why` of every node says that there are no compute shaders.
- [ ] **Step 5: Run** the js layer whole on both backends with `--adapter swiftshader --onnx-suite X:/claude-onnx-cases9`, and once on a real GPU on the Linux box. Format, commit.

### Task 5: Documentation

**Files:**
- Modify: `crates/compushady/src/onnx/{mod,runner}.rs`, `README.md`, the spec

- [ ] **Step 1:** `mod.rs`: the section "On the CPU" becomes "A model of any shape": what a `Runner` with a device does, when it is worth it (the first run compiles; small work stays on the CPU), an example with `device` and `report`, and the list of what the GPU may answer differently: NaN, infinities, an index out of range, a broken model. `run_async`'s future is not `Send`.
- [ ] **Step 2:** AveragePool: say that PyTorch and onnxruntime agree with `Session`, and the 1.24 suite with `Runner`.
- [ ] **Step 3:** The spec: `gpu_work` in the API, the measured size of the browser file, the AveragePool decision. `README.md`: the sentences on `Runner`.
- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --doc onnx` on WARP, `cargo doc -p compushady --features onnx --no-deps`, and clippy (nothing in the files of onnx). Commit.

## Done when

- The suite passes 524 cases without a device and the same 524 with one, on WARP, both Linux cards, Metal and Chrome.
- 222 cases have every node on the GPU.
- The six models run whole on the GPU and match onnxruntime.
- `Session`'s tests pass unchanged.
