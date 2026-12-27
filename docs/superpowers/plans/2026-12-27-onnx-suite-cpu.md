# compushady::onnx step 9 (the whole suite, a Runner on the CPU) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the ONNX project's own test suite, unmodified, and get a first honest score with a `Runner` that has today's 57 operators on the CPU.

**Architecture:** A script writes the suite's 2251 cases into files as they are. `Runner` walks the nodes of a model on `Value`s in memory, so shapes are known only when it runs. Each operator is a function from a `Call` to its outputs; floats of every size are computed as f64 and integers as i128, then rounded or wrapped to their type. `Session` does not change.

**Tech Stack:** Rust 2024, no new dependencies; Python with onnx 1.24.0 for the cases.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md`

## Global Constraints

- `Session`, `passes` and `kernels` do not change, and their tests stay as they are.
- What we do not handle is an error that names the node: `Error::Unsupported` for what ONNX allows, `Error::Value` for a wrong model or input. Never a wrong answer.
- A model file is not trusted: no panic, and no tensor is allocated before `Call::elements` finds room for it. Time is not bounded in this step (see below).
- No new dependencies. Nothing of the suite is committed but the list of open cases.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. The `Runner` and the suite open no device. Other tests run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. The cases are in `X:/claude-onnx-cases9`.
- Linux: the Linux box, in its test folder (cases in `cases9`), builds with `nice` and `-j 4`. This step needs no GPU there, so no lock.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole step was built and run. It is five commits on the local branch `onnx-suite-draft`, one for each task, on top of `3e1405e`. A task starts from its commit and is done when what it says below holds and a reviewer has read the code; the draft has not been reviewed.

| Task | Commit | Cases that pass | Need operators we lack | Open, listed |
|---|---|---|---|---|
| 1 | bb05b67 | 129 | 2100 | 22 |
| 2 | 86c9f35 | 310 | 1819 | 122 |
| 3 | 0d8eb05 | 423 | 1706 | 122 |
| 4 | ad334d0 | 524 | 1605 | 122 |
| 5 | 7d7a78e | 524 | 1605 | 122 |

What else the draft showed:

- The suite takes 0.25 s (unoptimised build, 6 threads), and gives the same numbers on Windows and Linux.
- Six real models of 3.7 to 103 MB (classification and detection) match onnxruntime within 1e-3, in 0.8 to 10.4 s each in an optimised build. onnxruntime takes 3 to 49 ms: this is a reference, not a fast path.
- 94,200 damaged models: 30,600 got as far as running, and none panicked.
- 748 unit tests and the 69 device tests of `Session` pass on WARP; clippy has nothing to say of the new files.

Not covered: the Mac, wasm32.

## Decisions to know about

- **The score counts whole cases.** `PASSED` in the test is the exact number, so both a loss and a gain show. A case that needs an operator we lack is counted, not listed: the runner's own error names the operator. Every other case that does not pass is in `tests/onnx_suite_open.txt` with its reason.
- **What is open (122):** 100 casts to or from float8, 4-bit and 2-bit types (step 12); 15 models with only the `ml` or training operators (step 13); 4 of Dropout with random numbers; 3 in operator set 1.
- **A window over the end of an AveragePool** that `ceil_mode` adds counts all of its kernel with `count_include_pad`, as the suite wants.
- **Not in this step, and an error:** integers in Gemm, external data, an If inside of an If, model-local functions.
- **Time is not bounded.** The memory limit bounds each tensor, not how long a pool with a huge kernel takes. Step 11 adds a limit together with Loop.
- `Runner` is not in Python, C or JavaScript yet (step 14).
- The growth of the browser file is measured in step 10, as the Runner is not in it before.

---

### Task 1: Values, the suite, and a Runner that moves data

**Files:**
- Create: `scripts/onnx_suite.py`, `crates/compushady/src/onnx/value.rs`, `crates/compushady/src/onnx/runner.rs`, `crates/compushady/src/onnx/cpu/mod.rs`, `crates/compushady/src/onnx/cpu/data.rs`, `crates/compushady/tests/onnx_suite.rs`, `crates/compushady/tests/onnx_suite_open.txt`
- Modify: `crates/compushady/src/onnx/proto.rs` (`TensorProto::array`, double and string data), `crates/compushady/src/onnx/graph.rs` (three items become `pub(super)`), `crates/compushady/src/onnx/mod.rs`, `crates/compushady/Cargo.toml`

**Interfaces:**
- Produces, public: `Value { Array(Array), Sequence(Vec<Value>), Nothing }`; `Array::new::<T: Scalar>(&[usize], &[T])`, `from_bytes(ElementType, &[usize], Vec<u8>)`, `from_strings`, `element_type()`, `shape()`, `to_vec::<T>()`, `bytes()`, `strings()`; `RunnerOptions::memory(u64)`; `Runner::new(&Model, RunnerOptions)`, `Runner::run(&[(&str, Value)]) -> Result<Vec<(String, Value)>>`; `ElementType::from_onnx(i32)`.
- Produces, for the kernels: `Numbers { Floats(Vec<f64>), Integers(Vec<i128>) }`, `Array::numbers()`, `Array::of_numbers(ElementType, Vec<usize>, &Numbers)`, `Array::take(shape, offsets, fill)`, and in `cpu`: `Call` (`array`, `optional`, `ints`, `floats`, `single`, attribute readers, `axis`, `axes`, `broadcast`, `elements`, `result`), `strides`, `walk`, `spread`, and `kernel(op) -> Option<fn(&Call) -> Result<Vec<Value>>>`.

Operators: Identity, Dropout, Constant, ConstantOfShape, Shape, Range, EyeLike, Reshape, Flatten, Squeeze, Unsqueeze, Transpose, Expand, Concat, Split, Slice, Gather, Pad, If.

- [ ] **Step 1: Apply the draft**

```bash
git cherry-pick bb05b67
```

- [ ] **Step 2: See the test fail when the score is wrong.** Set `PASSED` to 130 and run

```bash
COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9 cargo test -p compushady --features onnx --test onnx_suite -- --nocapture
```

Expected: FAIL, `the number of cases that pass changed`, left 129, right 130. Put 129 back and run again: PASS with `129 pass, 2100 need operators we do not have, 22 are open as listed`.

- [ ] **Step 3: Read the code against these rules,** adding a unit test for each that has none:
  - `encode` rounds to even and gives back every finite float16 and bfloat16; a value too large is infinity.
  - A shape whose product does not fit in 64 bits, or has a 0 and huge other sizes, is no panic.
  - Slice takes starts, ends and steps up to both ends of int64; Gather and every axis take negatives from the end; Range with a step of 0 is an error.
  - Pad with negative pads takes elements away first and then repeats what is left.
  - The scope of an If sees the values around it, and those live until the If is done.
  - A value is freed after its last reader, and `memory` counts what is alive.

- [ ] **Step 4: Run the unit tests, format, commit**

```bash
cargo test -p compushady --features onnx --lib onnx::value
rustfmt --edition 2024 --config skip_children=true crates/compushady/src/onnx/value.rs crates/compushady/src/onnx/runner.rs crates/compushady/src/onnx/cpu/*.rs crates/compushady/tests/onnx_suite.rs
git commit -am "onnx: tests of the runner's values"
```

`Call::floats` and `Call::result` are unused until Task 2: that warning is expected here only.

### Task 2: Elementwise operators

**Files:**
- Create: `crates/compushady/src/onnx/cpu/elementwise.rs`
- Modify: `crates/compushady/src/onnx/cpu/mod.rs`, `crates/compushady/src/onnx/runner.rs` (its tests and example), `crates/compushady/tests/onnx_suite.rs`, `crates/compushady/tests/onnx_suite_open.txt`

**Interfaces:**
- Consumes: `Call`, `Numbers`, `spread`, `data::joined` from Task 1.
- Produces: `elementwise::{arithmetic, equal, choose, clip, cast, unary}`, each `fn(&Call) -> Result<Vec<Value>>`.

Operators: Add, Sub, Mul, Div, Mod, Pow, Max, Min, Equal, Where, Clip, Cast, Relu, Sigmoid, HardSigmoid, HardSwish, LeakyRelu, Tanh, Sqrt, Exp, Log, Erf, Reciprocal, Softplus.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 86c9f35`
- [ ] **Step 2: Run the suite** (as in Task 1). Expected: `310 pass, 1819 need operators we do not have, 122 are open as listed`.
- [ ] **Step 3: Read the code against these rules,** adding a unit test for each that has none:
  - Integers wrap at the size of their type; a division or Mod by an integer 0 is an error; the smallest integer divided by -1 is no panic.
  - Mod has the sign of the divisor, with `fmod` that of the dividend. Max and Min keep a NaN.
  - Only Pow takes two types, and the result has that of the base.
  - Clip with a lower bound above the upper one gives the upper one. Before operator set 11 the bounds are attributes.
  - A Cast from float to integer drops the fraction; anything but 0 is true.
  - Erf is right to 1e-13 on both sides of 2, and Softplus does not overflow at 1000.
- [ ] **Step 4: Run and commit**

```bash
cargo test -p compushady --features onnx --lib onnx::runner
cargo test -p compushady --features onnx --lib onnx::cpu
cargo test -p compushady --features onnx --doc onnx
git commit -am "onnx: tests of elementwise operators on the CPU"
```

Expected: the six tests of the runner, those of `cpu`, and three examples pass.

### Task 3: Products, reductions and normalisations

**Files:**
- Create: `crates/compushady/src/onnx/cpu/matrix.rs`, `crates/compushady/src/onnx/cpu/einsum.rs`
- Modify: `crates/compushady/src/onnx/cpu/mod.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `Call`, `Numbers`, `strides`, `walk`, `spread` from Task 1.
- Produces: `matrix::{gemm, mat_mul, softmax, reduce, batch_normalization}`, `einsum::einsum`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 0d8eb05`
- [ ] **Step 2: Run the suite.** Expected: `423 pass, 1706 need operators we do not have, 122 are open as listed`.
- [ ] **Step 3: Read the code against these rules,** adding a unit test for each that has none:
  - Gemm takes a first input of any rank from operator set 29 on, and of two dimensions before. A `beta` of 0 leaves the bias out, a NaN in it too.
  - MatMul of one dimension drops the one it adds; batches broadcast; integers wrap.
  - Softmax before operator set 13 joins the dimensions from its axis on, and defaults to axis 1; after, one axis, the last by default. Large inputs do not overflow.
  - ReduceMax over no elements is minus infinity, or the smallest integer; `noop_with_empty_axes` is honoured.
  - Einsum: a letter twice in a term is a diagonal, `...` broadcasts, letters without an output are sorted, any number of inputs; an output letter that no input has, or has twice, is an error.
  - BatchNormalization in training returns the running mean and variance, from operator set 14 on.
- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --lib onnx::cpu`, format, and commit as "onnx: tests of products on the CPU".

### Task 4: Convolutions, pools and Resize

**Files:**
- Create: `crates/compushady/src/onnx/cpu/window.rs`, `crates/compushady/src/onnx/cpu/resize.rs`
- Modify: `crates/compushady/src/onnx/cpu/mod.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `Call`, `Array::take`, `strides`, `walk` from Task 1.
- Produces: `window::{conv, conv_transpose, max_pool, average_pool, global_average_pool}`, `resize::resize`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick ad334d0`
- [ ] **Step 2: Run the suite.** Expected: `524 pass, 1605 need operators we do not have, 122 are open as listed`.
- [ ] **Step 3: Read the code against these rules,** adding a unit test for each that has none:
  - Any number of dimensions and any batch; groups that do not divide the channels, a kernel that does not fit, strides or dilations of 0 are errors.
  - `auto_pad` SAME puts the odd one at the end for SAME_UPPER and at the start for SAME_LOWER.
  - With `ceil_mode` a window must start inside of the input or the padding before it.
  - ConvTranspose honours `output_padding` and `output_shape`, and checks both against wrong lengths and overflow.
  - MaxPool's indices count over the whole tensor, by columns first with `storage_order` 1.
  - Resize: each mode, `coordinate_transformation_mode`, `antialias`, `exclude_outside`, `keep_aspect_ratio_policy`; one of scales and sizes, not both; a size of 0 is no panic.
- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --lib onnx::cpu`, format, and commit as "onnx: tests of convolutions on the CPU".

### Task 5: Documentation, damaged files, other platforms

**Files:**
- Modify: `crates/compushady/src/onnx/mod.rs`, `crates/compushady/tests/onnx_suite.rs`, `README.md` (the ONNX section)

- [ ] **Step 1: Apply the draft:** `git cherry-pick 7d7a78e`
- [ ] **Step 2: README.** In the ONNX section say, in two sentences, that the Rust module also has a `Runner` that runs a model on the CPU, and that Python and JavaScript do not have it yet.
- [ ] **Step 3: Run both tests of the suite.** Expected: the numbers of Task 4, and more than 1000 damaged models (6349 in the draft) with no panic.
- [ ] **Step 4: Check that nothing else moved**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --lib --test onnx --test onnx_image -- --test-threads=1
cargo clippy -p compushady --features onnx --tests
cargo check -p compushady --features onnx --target wasm32-unknown-unknown
```

Expected: all pass, no lint in the new files, and the module builds for browsers.

- [ ] **Step 5: Linux and the Mac.** Run the suite on both (no GPU, no lock). Expected: the same numbers.
- [ ] **Step 6: Real models.** Compare the six models in `models` on the Linux box with onnxruntime through `.case` files, in an optimised build. Expected: all within 1e-3.
- [ ] **Step 7: Commit** as "onnx: the runner in the README".
