# compushady::onnx step 11, part 1 (small operators) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `Runner` 63 more operators on the CPU (comparisons, booleans, bits, activations, reductions, running totals), which takes the ONNX suite from 524 to 1288 passing cases of 2251.

**Architecture:** Each operator is a function from a `Call` to its outputs, as the 57 before it. Two new files hold the new families, `cpu/logic.rs` and `cpu/reduce.rs`; `elementwise.rs` and `matrix.rs` grow or shrink around them. `Session` and the islands do not change: a node of a new operator runs on the CPU, and the nodes around it can still go to the GPU.

**Tech Stack:** Rust 2024, plain JavaScript for the browser test. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (step 11, whose parts are listed there).

## Global Constraints

- `Session`, `passes`, `kernels` and `islands` do not change, and their tests stay as they are. In `graph.rs` only `check_form` learns the new operators.
- What we do not handle is an error that names the node: `Error::Unsupported` for what ONNX allows, `Error::Value` for a wrong model or input. Never a wrong answer.
- A model file is not trusted: no panic, and no tensor or working copy is allocated before `Call::elements`, `numbers`, `copies_fit` or `bytes_fit` finds room for it.
- Every type that ONNX allows and `Array::numbers` reads works: all floats of 16 to 64 bits, all integers of 8 to 64.
- No new dependencies. Nothing of the suite is committed but the list of open cases.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. Cases: `COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9`, `COMPUSHADY_ONNX_CASES=X:/claude-onnx-cases8`.
- Build once with `--no-run`, then run the test programs side by side, but `onnx_suite` on its own: its device tests use six threads.
- Linux: the Linux box, in its test folder, `nice` builds with `-j 4`, GPU runs under the lock, one card after the other.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole part was built and run. It is four commits on the local branch `onnx-operators-draft`, one for each task, on top of `153713a`. A task starts from its commit and is done when what it says below holds and a reviewer has read the code. The draft has not been reviewed, and it has no unit tests of the new operators.

| Task | Commit | Cases that pass | Need operators we lack | Open, listed |
|---|---|---|---|---|
| before | | 524 | 1605 | 122 |
| 1 | ba4e525 | 859 | 1216 | 176 |
| 2 | 31677a6 | 1016 | 1059 | 176 |
| 3 | 7cfbe8e | 1288 | 769 | 194 |
| 4 | 9ba8b22 | 1288 | 769 | 194 |

What else the draft showed, all on this PC (WARP):

- With a device the same 1288 cases pass, and 222 of them are wholly on the GPU, as before.
- The 435 unit tests of `onnx::`, `onnx_runner` (38) and `onnx_conformance` pass.
- 15,440 damaged models were built and 6,745 of them ran to the end; none panicked.
- The device tests of the suite compile many small islands and took over six minutes one case after the other. On six threads (Task 4) the whole of `onnx_suite` takes 97 s, with the same counts.

Not covered: Linux, the Mac, a browser, and any GPU.

## Decisions to know about

- **72 more cases are on the open list.** None is a wrong answer of a new operator:
  - 48 are a CastLike to or from float8, 4-bit and 2-bit types: step 12, as the same casts are already.
  - 18 are LogSoftmax spelled out as simpler operators (`logsoftmax_small_log_probability_*_expanded` and `_expanded_ver18`). They add a tiny number to 1 in the tensor's own type, which leaves 1, and expect the digits that were lost. ONNX's own evaluator fails those we gave it. They stay on the list for good. LogSoftmax itself, and its newer spelling with Log1p, pass.
  - 6 are Attention spelled out for float16 and bfloat16, wrong by one unit in the last place. The expected values come from numpy, which rounds to 16 bits after every step inside of Softmax and MatMul; we round once, at the end. Step 12 decides whether to round as numpy does.
- **No operator gets a GPU kernel.** That is step 15. A Less or a Not in the middle of a model splits its island in two.
- **ReduceLogSum and ReduceLogSumExp of integers** are `Unsupported`. ONNX allowed them until operator set 27, never said how to round, and its own evaluator refuses them.
- **A BitCast of elements of less than a byte** is `Unsupported`, since the bits of a byte that they leave free are not defined here.
- **Shrink of integers** adds a fraction and drops what is behind the point, exactly, also beyond 2^53.
- **An ArgMax over NaNs** takes the first NaN, as numpy does; ONNX does not say.
- **The test that a `Runner` and a `Session` have the same operators** becomes one that a `Runner` has all those of a `Session`.

---

### Task 1: Comparisons, booleans, bits, CastLike and Size

**Files:**
- Create: `crates/compushady/src/onnx/cpu/logic.rs`
- Modify: `crates/compushady/src/onnx/cpu/{mod,elementwise,data}.rs`, `crates/compushady/src/onnx/graph.rs` (`check_form`), `crates/compushady/tests/onnx_suite.rs` (`PASSED`), `crates/compushady/tests/onnx_suite_open.txt`

**Interfaces:**
- Consumes: `Call`, `spread`, `Numbers`, `element_size`.
- Produces: `logic::{compare, both, not, is, bits, bitwise_not, bit_cast}`, `elementwise::cast_like`, `data::size`, each `fn(&Call) -> Result<Vec<Value>>`. `elementwise::equal` is gone: `logic::compare` does it.

Operators: Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not, IsInf, IsNaN, BitShift, BitwiseAnd, BitwiseOr, BitwiseXor, BitwiseNot, BitCast, CastLike, Size.

- [ ] **Step 1: Apply the draft:** `git cherry-pick ba4e525`, and reword it to "onnx: comparisons, booleans and bits on the CPU".
- [ ] **Step 2: Run the suite's CPU test**

```bash
COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9 cargo test -p compushady --features onnx --test onnx_suite -- --nocapture --exact suite
```

Expected: `859 pass, 1216 need operators we do not have, 176 are open as listed`.

- [ ] **Step 3: Read the code against these rules,** adding a unit test in `logic.rs` for each that has none:
  - Nothing is less than, equal to or greater than a NaN, and 0.0 equals -0.0. Two int64 that one f64 would hold as the same number still compare as different.
  - Less and the like refuse booleans and strings; Equal takes both. And, Or, Xor and Not take booleans alone.
  - Shapes broadcast both ways; two inputs of different types are an error.
  - BitShift by the width of the type or more, or by a negative number, leaves 0, or -1 for a negative number to the right. Signed types are an error before operator set 28. A direction other than LEFT and RIGHT is an error.
  - BitwiseNot of an unsigned 0 is the largest number of its type.
  - BitCast between types of one size keeps the bits of a NaN; to bool any byte but 0 is true; between sizes, and of strings, is an error.
  - IsInf honours `detect_negative` and `detect_positive`, and both at 0.
  - CastLike reads only the type of its second input, which may be empty. Size of an empty tensor of huge sizes is 0.
- [ ] **Step 4: Run and commit**

```bash
cargo test -p compushady --features onnx --lib onnx::cpu
rustfmt --edition 2024 --config skip_children=true crates/compushady/src/onnx/cpu/logic.rs
git commit -am "onnx: tests of comparisons and bits on the CPU"
```

### Task 2: Activations, Sum, Mean and PRelu

**Files:**
- Modify: `crates/compushady/src/onnx/cpu/{mod,elementwise}.rs`, `crates/compushady/src/onnx/graph.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `elementwise::{arithmetic, unary, spread_numbers}` as they are.
- Produces: `elementwise::p_relu`; `arithmetic` also does Sum and Mean, `unary` the rest.

Operators: Abs, Neg, Sign, Ceil, Floor, Round, Expm1, Log1p, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Asinh, Acosh, Atanh, Elu, Selu, Celu, Gelu, Mish, Swish, Softsign, ThresholdedRelu, Shrink, PRelu, Sum, Mean.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 31677a6`, reworded to "onnx: activations, Sum, Mean and PRelu on the CPU".
- [ ] **Step 2: Run the suite** (as in Task 1). Expected: `1016 pass, 1059 need operators we do not have, 176 are open as listed`.
- [ ] **Step 3: Read the code against these rules,** adding a unit test in `elementwise.rs` for each that has none:
  - Abs, Neg, Sign and Shrink take integers; the smallest int64 wraps to itself in Abs and Neg and is no panic; Neg of an unsigned type is an error. Every other operator of `unary` but Relu refuses integers.
  - Round takes a half to the even neighbour. Sign of a NaN is a NaN.
  - The defaults are ONNX's: alpha 1.67326319 and gamma 1.05070102 for Selu, 1.0 for the alpha of Elu, Celu, Swish and ThresholdedRelu, 0.0 and 0.5 for the bias and lambd of Shrink.
  - Celu keeps a NaN, and a negative alpha is no panic. Gelu takes `none` and `tanh`; another text is an error.
  - Shrink of integers is exact beyond 2^53, drops the fraction towards 0, and refuses a bias or lambd that is not finite.
  - Sum and Mean take one input or many, broadcast them, and refuse integers.
  - PRelu spreads the slope to the shape of x, never x to that of the slope; integers wrap.
- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --lib onnx::cpu`, format, and commit as "onnx: tests of activations on the CPU".

### Task 3: Reductions, places, running totals, LogSoftmax and Hardmax

**Files:**
- Create: `crates/compushady/src/onnx/cpu/reduce.rs`
- Modify: `crates/compushady/src/onnx/cpu/{mod,matrix}.rs`, `crates/compushady/src/onnx/graph.rs`, `crates/compushady/src/onnx/runner.rs` (one test names an operator nobody has), `crates/compushady/tests/onnx_suite.rs`, `crates/compushady/tests/onnx_suite_open.txt`

**Interfaces:**
- Consumes: `Call`, `strides`, `signed`, `walk`, `count`.
- Produces: `reduce::{reduce, arg, cumulate}`; `reduce` moved here from `matrix`. `matrix::softmax` also does LogSoftmax and Hardmax. In `graph.rs`, `axes_are_an_input(op, opset)`.

Operators: ReduceSum, ReduceProd, ReduceMin, ReduceL1, ReduceLogSum, ReduceLogSumExp, ReduceSumSquare, ArgMax, ArgMin, CumSum, CumProd, LogCumSumExp, LogSoftmax, Hardmax.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 7cfbe8e`, reworded to "onnx: reductions, ArgMax and running totals on the CPU".
- [ ] **Step 2: Run the suite.** Expected: `1288 pass, 769 need operators we do not have, 194 are open as listed`.
- [ ] **Step 3: Move the tests of reductions** from `matrix.rs` to `reduce.rs` (those named `reductions_*`, `no_axes_can_mean_no_reduction`, `keepdims_0_drops_the_reduced_dimensions`, and the part of `flags_are_0_or_1` that is about reductions), with the helpers they need. They pass unchanged.
- [ ] **Step 4: Read the code against these rules,** adding a unit test for each that has none:
  - The axes of ReduceSum are an input from operator set 13 on, those of the others from 18 on, and an attribute before: the wrong one of the two is an error.
  - Over no elements: a sum is 0 and not -0, a product 1, ReduceMin the largest number of the type or infinity, ReduceLogSum and ReduceLogSumExp minus infinity.
  - ReduceMin takes booleans from operator set 20 on. The largest and the smallest keep a NaN.
  - ReduceSum, ReduceProd, ReduceSumSquare, CumSum and CumProd of integers wrap at the size of their type; two uint64 at their largest are no panic.
  - ReduceLogSumExp of 1000 does not overflow, and of infinities gives one.
  - ArgMax and ArgMin take the first of equal ones, with `select_last_index` the last; negative axes; an axis of no elements is an error unless the output is empty too.
  - CumSum with `exclusive` starts with 0, CumProd with 1; `reverse` runs from the end. LogCumSumExp has neither attribute and refuses them (the draft takes them); the axis is one number.
  - LogCumSumExp of two equal infinities is that infinity.
  - LogSoftmax of `[0, -40]` starts with -4.2e-18, not 0. Hardmax marks the first of equal ones, and joins the dimensions before operator set 13.
- [ ] **Step 5: Run** `cargo test -p compushady --features onnx --lib onnx::`, format, and commit as "onnx: tests of reductions on the CPU".

### Task 4: The suite on several threads, documentation, other platforms

**Files:**
- Modify: `crates/compushady/tests/onnx_suite.rs`, `crates/compushady/src/onnx/mod.rs`, `js/test/onnx_tests.js`, the spec

- [ ] **Step 1: Apply the draft:** `git cherry-pick 9ba8b22`, reworded to "onnx: the suite on several threads, the runner's operators in the documentation".
- [ ] **Step 2: Check that no case is lost on the threads.** `on_each` returns one result a case, in the order of the names, and a panic is a failure of its case. Set `ON_THE_GPU` to 221 and see `suite_on_the_gpu` fail with left 222, right 221; put it back.
- [ ] **Step 3: Run everything of `onnx` on WARP.** Expected: `onnx::` unit tests, `onnx` 70, `onnx_image` 13, `onnx_runner` 38, `onnx_conformance`, `onnx_suite` (1288 and 222) and `onnx::` of `compushady-capi` pass; clippy and `cargo doc` say nothing new of `onnx`.
- [ ] **Step 4: The browser.** Build the JavaScript package and run its tests on SwiftShader, WebGPU and WebGL2. Expected in the suite: 1284 on the CPU and 1284 with a device (the other four have strings, sequences or optionals), 222 wholly on the GPU with WebGPU and 0 with WebGL2. Write the size of the wasm file before and after, plain and with gzip, into the spec under "Size".
- [ ] **Step 5: Linux and the Mac.** `onnx_suite` and `onnx_runner` on both Linux cards, with and without validation layers, and on the Mac. Expected: the same numbers and no validation message. The suite now uses a device from six threads: a lost device or a message that WARP does not have is a finding, not something to list.
- [ ] **Step 6: Times.** mobilenetv2 and resnet50 in a `Runner`, before and after, in turns on one Linux card. Expected: no difference.
- [ ] **Step 7: The spec.** In the table of the parts of step 11 mark part 1 as done, with its score. Commit as "onnx: score and size of the small operators".
