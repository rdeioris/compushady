# compushady::onnx step 15, small operators on the GPU Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give 48 operators that run only on the CPU a GPU version, which takes the cases of the ONNX suite with every node on the GPU from 324 to 692 of the 1802 that pass.

**Architecture:** No new pass and no new kind of kernel. Functions of one number are steps of `Op::Unary`, so they fuse into the Conv, MatMul or Add before them as Relu does. Booleans get a place on the GPU as `Element::Mask`, the floats 1 and 0, which until now only the condition of a Where had. Sums of many inputs become a chain of additions, and reductions are more kinds of the `Reduction` there is. `Session` and the islands of `Runner` both gain from it.

**Tech Stack:** Rust 2024, WGSL. No new crates.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (step 15; "Not strict on the GPU"; "What part 3 of step 11 leaves for step 15").

## Global Constraints

- What we do not handle is an error that names the node of the file: `Error::Unsupported` for what ONNX allows, `Error::Value` for a wrong model or input. Never a wrong answer.
- Where the GPU could give another answer than the CPU, the node stays on the CPU: integers beyond 32 bits, arithmetic of int64, integers divided by 0. Infinities and NaNs depend on the driver, as the documentation says.
- A model file is not trusted: no panic, and no overflow.
- `PASSED` stays 1802. `ON_THE_GPU` is the same on every device with compute shaders, and no model that ran on the GPU goes back to the CPU.
- No new dependencies. Nothing of the suite is committed but the list of open cases.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`, `CARGO_INCREMENTAL=0`. Cases: `COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9`, `COMPUSHADY_ONNX_CASES=X:/claude-onnx-cases8`.
- Build once with `--no-run`, then run the test programs side by side.
- Linux: the Linux box, in its test folder, builds with `nice` and `-j 4`, GPU runs under the lock. Send the whole tree with `git archive`.
- **A test without a device passes.** On a real card, look for the card's name in the output of `suite_on_the_gpu`: without it the run proves nothing. Check as well that the program is the new one: two source folders with one target folder can give the old one.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole was built and run. It is four commits on the local branch `onnx-gpu-small-draft`, one for each of the tasks 1 to 4, on top of `7e87d5c`. A task starts from its commit and is done when what it says below holds and a reviewer has read the code. Nobody has reviewed the draft.

| Task | Commit | Operators | Cases all on the GPU |
|---|---|---|---|
| before | | | 324 |
| 1 | bc2a378 | 27 | 390 |
| 2 | 0c88d91 | 11 | 542 |
| 3 | 6b2c092 | 10 | 692 |
| 4 | fa4e784 | tests only | 692 |

What ran, each time with 1802 cases passing:

| Where | What | Result |
|---|---|---|
| WARP (D3D12) | each of the commits 1 to 3 alone: 684 unit tests of `onnx::`, `onnx`, `onnx_runner`, `onnx_loops`, `onnx_suite`. From commit 2 `onnx_conformance` too | pass |
| WARP | 3,900 random graphs, with the operators of Task 4 in them | no difference from the CPU |
| Apple M2 Pro (Metal) | all of it, the final draft | pass |
| RX 6650 XT (Vulkan), with and without validation | `onnx`, `onnx_runner`, `onnx_loops`, `onnx_suite`, on a draft without the last fix of Task 2 | pass, no message |
| Browser, SwiftShader, WebGPU and WebGL2 | the page's tests and the Rust ones, on the same older draft | pass |
| **GTX 1070 Ti** | **nothing.** The box's NVIDIA driver was updated by the system and does not match the loaded kernel module, so the card gives no device until the box restarts | **not covered** |

The browser runs also cover the last changes of step 11, part 4, which had not been in a browser before.

Time, median of 15 runs in ms, two rounds. Six layers of MatMul, the operator, MatMul, for 128 tokens; before, the operator ran on the CPU and cut the model into pieces:

| Between the MatMuls | M2 Pro before | after | RX 6650 XT before | after |
|---|---|---|---|---|
| Gelu, 256 wide | 6.30, 4.61 | 1.28, 1.05 | 10.35, 10.49 | 1.51, 2.22 |
| Gelu, 768 wide | 20.31, 20.39 | 7.60, 7.58 | 43.06, 43.28 | 6.41, 6.36 |
| Less and Where, 768 wide | 20.72, 20.76 | 7.58, 7.60 | 32.73, 32.74 | 6.42, 6.84 |
| ReduceSum and Sub, 768 wide | 10.92, 10.92 | 7.73, 7.74 | 15.09, 16.94 | 9.08, 9.10 |

The browser file grows from 4,049,853 to 4,083,568 bytes, with gzip -9 from 1,386,632 to 1,393,293 (0.5% more), without `wasm-opt`.

The three tests that the steps below add were run on WARP against the draft, and pass.

Not covered either: a real model with these operators, and the speed of models without them.

## The operators

| Task | Operators |
|---|---|
| 1 | Abs, Neg, Sign, Ceil, Floor, Round, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Asinh, Acosh, Atanh, Expm1, Log1p, Selu, Celu, Gelu, Mish, Swish, Softsign, ThresholdedRelu, Shrink |
| 2 | Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not, Sum, Mean, PRelu. Also Equal of computed values, Max and Min of more than two inputs, Cast to and from bool, and moving booleans |
| 3 | ReduceSum, ReduceProd, ReduceMin, ReduceL1, ReduceLogSum, ReduceLogSumExp, ReduceSumSquare, ArgMax, ArgMin, LogSoftmax |

Left out on purpose, and still on the CPU:

- IsInf and IsNaN: a shader compiler may assume that there are none.
- BitShift, the bitwise operators and BitCast; reductions, Abs, Sign and Neg of integers.
- CumSum, CumProd, Hardmax, GeGLU, SwiGLU, Tile, Trilu, DepthToSpace and the operators by index: each needs a kernel of its own.
- The masks of an Attention, which are made with some of these.

## Decisions to know about

- **Sine and the like are our own code.** Vulkan asks for no more of a driver's `sin` than an error of 1/2048, and for nothing with large angles. `kernels/functions.rs` reduces the angle with integers, so 1e20 is as good as 1. All are within 3e-6 of the right number, relative, on the four devices above.
- **The `exp` of a GPU is 2.8e-6 off near 88,** the same on every device we have, as it goes through `exp2`. Sinh, Cosh and Expm1 inherit this, and the test allows 5e-6.
- **A boolean is a float on the GPU,** 1 or 0, and 4 bytes instead of 1. `Session` still refuses booleans as inputs and outputs of a model; between its nodes they may be anywhere. A `Runner` takes and returns them as before.
- **A single boolean made of values from before the island stays on the CPU.** It is what a loop or an If reads next. On the GPU every pass would wait for it.
- **Comparisons of int64 are on the GPU** if the numbers fit 32 bits, as they then are exact. Arithmetic of int64 stays on the CPU, as it was.
- **Models that were an error in `Session` now work:** Equal of computed values, and Where by a computed condition. An If by a computed condition is still unsupported there.
- **Celu with an alpha that is not above 0, or whose reciprocal is no finite float, is unsupported in a `Session`** and runs on the CPU in a `Runner`.
- **ReduceL1, ReduceL2, ReduceSumSquare and ReduceLogSum over no axes** stay unsupported on the GPU, as ReduceL2 was. They are functions of each value there.
- **One case of the suite is compared loosely in the browser:** the log of 0 is -88 on SwiftShader, and that of a number below 0 is 0. `test_log1p_special_values_float32` only compares its finite values there.

## Files

| File | What changes |
|---|---|
| `src/onnx/kernels/functions.rs` (new) | The WGSL of the 15 functions that WGSL lacks or is not exact in |
| `src/onnx/kernels/map.rs` | `compare`, `not`, Cast to bool, PRelu |
| `src/onnx/kernels/reduce.rs` | The reductions, `arg`, LogSoftmax |
| `src/onnx/kernels/mod.rs` | The steps of a `Unary`, and the functions in front of a kernel |
| `src/onnx/graph.rs` | `SUPPORTED`, the lowering, `Function`, `Comparison`, `Op::Compare`, `Op::Not`, `Op::Arg` |
| `src/onnx/passes/shapes.rs` | Shapes and element types; constant booleans as masks (`read_as_floats`, `float_operands`) |
| `src/onnx/passes/fold.rs` | The same operators on constants |
| `src/onnx/stretch.rs`, `islands.rs` | Which nodes a `Runner` gives to the GPU; booleans read back |
| `tests/onnx.rs`, `tests/onnx_runner.rs`, `tests/onnx_suite.rs`, `js/test/onnx_tests.js` | Tests |

All paths but `js/` are under `crates/compushady`.

---

### Task 1: Functions of one number

**Files:**
- Create: `crates/compushady/src/onnx/kernels/functions.rs`
- Modify: `src/onnx/graph.rs`, `src/onnx/kernels/mod.rs`, `src/onnx/passes/fold.rs`, `src/onnx/stretch.rs`, `src/onnx/cpu/elementwise.rs` (`gelu` becomes `pub(crate)`)
- Test: `tests/onnx.rs`, `tests/onnx_runner.rs`, `tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `Op::Unary(Vec<Unary>)`, `fuse.rs` as it is.
- Produces: `Unary::{Abs, Sign, Ceil, Floor, Round, Softsign, Swish { alpha }, GeluTanh, Threshold { alpha }, Shrink { bias, bound }, Function(Function)}`; `enum Function { Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Asinh, Acosh, Atanh, Expm1, Log1p, Gelu, Mish }`; in `functions.rs`, `call(function, v, ty) -> String` and `functions(act) -> String`, the source that has to stand before a kernel with these steps.

The heart of it, for a large angle: the product of the mantissa and the bits of 2/pi that matter at this exponent, in integers. Nothing in it can be reordered by a compiler that takes floats for real numbers.

```wgsl
fn quarter(x: f32) -> Quarter {
    if (abs(x) <= 0.7853981) { return Quarter(0u, x); }
    let bits = bitcast<u32>(x);
    let mantissa = (bits & 0x7fffffu) | 0x800000u;
    let skip = ((bits >> 23u) & 255u) - 120u;
```

- [ ] **Step 1: Apply the draft:** `git cherry-pick bc2a378`. Its subject stays: "onnx: functions of one number on the GPU".
- [ ] **Step 2: Check the numbers of `functions.rs`** against their sources: the coefficients against Cephes (`sinf.c`, `tanf.c`, `asinf.c`, `atanf.c`, `logf.c`), and the nine words of 2/pi against a computation with enough digits in Python:

```python
from mpmath import mp, floor, pi
mp.prec = 400
x = 2 / pi
print([hex(int(floor(x * 2**(32 * (i + 1)))) % 2**32) for i in range(8)])
```

Expected: `0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041, 0xfe5163ab, 0xdebbc561`. If `mpmath` is not there, use `fractions` with the series of Machin; do not install anything.

- [ ] **Step 3: Check `skip`.** It is unsigned. The smallest `x` that passes the first line has exponent 126, so it is at least 6 and at most 134, and `table[at + 3]` must be inside of the nine words for the largest. Infinity and NaN have exponent 255: the index must stay in the table there too, as WebGPU clamps it and a native driver need not.
- [ ] **Step 4: Run** `onnx` (`functions_keep_their_digits`: each function against f64 over 29 decades, angles next to multiples of pi/2, alone and after a Conv of 4 channels), `onnx_runner` (`small_operators_on_the_gpu`), `onnx_suite` and the unit tests of `onnx::`. Expected: 390 cases all on the GPU.
- [ ] **Step 5: Add to `tests/onnx.rs`** a model in which a fused step of each kind meets a folded constant: for each of the 27 operators, a node of a constant must be computed to the same as the kernel gives for an input with these numbers, within 5e-6 relative + 1e-7. Today only the kernels are compared, not `fold.rs`.

```rust
/// What is computed when the session is built is what the GPU would have made.
#[test]
fn functions_of_constants_are_those_of_the_gpu() {
    let x: Vec<f32> = (-9..=9).map(|i| i as f32 * 0.31).collect();
    for device in devices() {
        for op in ["Abs", "Neg", "Sign", "Ceil", "Floor", "Round", "Sin", "Cos", "Tan", "Atan", "Sinh", "Cosh",
            "Asinh", "Expm1", "Selu", "Celu", "Gelu", "Mish", "Swish", "Softsign", "ThresholdedRelu", "Shrink",
            "Asin", "Acos", "Atanh", "Log1p", "Acosh"] {
            let x: Vec<f32> = match op {
                "Asin" | "Acos" | "Atanh" | "Log1p" => x.iter().map(|v| v / 2.9).collect(),
                "Acosh" => x.iter().map(|v| v.abs() + 1.0).collect(),
                _ => x.clone(),
            };
            let count = x.len() as i64;
            let mut b = ModelBuilder::new(24);
            b.input("x", &[count]).floats("c", &[count], &x).floats("zero", &[], &[0.0]);
            b.output("y", &[count]).output("z", &[count]);
            b.node(op, &["x"], &["y"], &[]);
            // Of a constant; then the two that a session uploads beside what it computes.
            b.node(op, &["c"], &["k"], &[]);
            b.node("Mul", &["x", "zero"], &["none"], &[]).node("Add", &["none", "k"], &["z"], &[]);
            let model = Model::load(&b.build()).unwrap();
            let session = Session::new(&device, &model, Options::default()).unwrap();
            upload(&device, session.input("x").unwrap().buffer(), &x);
            session.run().unwrap();
            let [y, z] = ["y", "z"].map(|name| floats(&device, session.output(name).unwrap().buffer()));
            for ((y, z), x) in y.iter().zip(&z).zip(&x) {
                assert!((y - z).abs() <= 5e-6 * z.abs() + 1e-7, "{op} of {x}: {y}, as a constant {z}");
            }
        }
        clean(&device);
    }
}
```

- [ ] **Step 6: Format and commit** as "onnx: functions of constants are those of the GPU".

### Task 2: Booleans, sums of many and PRelu

**Files:**
- Modify: `src/onnx/graph.rs`, `src/onnx/kernels/map.rs`, `src/onnx/kernels/mod.rs`, `src/onnx/passes/fold.rs`, `src/onnx/passes/shapes.rs`, `src/onnx/stretch.rs`, `src/onnx/islands.rs`
- Test: `tests/onnx_runner.rs`, `tests/onnx_suite.rs`, `tests/onnx_refused.txt` (Max and Min of 3 inputs leave it), unit tests

**Interfaces:**
- Consumes: nothing of Task 1 but its test `small_operators_on_the_gpu`, which grows.
- Produces: `enum Comparison { Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor }` with `of_booleans()`; `Op::Compare(Comparison)`, `Op::Not`; `Arithmetic::Slope` (PRelu); `Element::Mask` also for a constant with `Data::F32` whose value has that element. `Op::Equal` is gone.

A comparison is an expression of a `map`, and so are the operators of booleans:

```rust
    let expression = match comparison {
        Comparison::Equal => "f32(a == b)",
        Comparison::Less => "f32(a < b)",
        Comparison::LessOrEqual => "f32(a <= b)",
        Comparison::Greater => "f32(a > b)",
        Comparison::GreaterOrEqual => "f32(a >= b)",
        Comparison::And => "a * b",
        Comparison::Or => "max(a, b)",
        Comparison::Xor => "abs(a - b)",
    };
```

- [ ] **Step 1: Apply the draft:** `git cherry-pick 0c88d91`. Its subject stays: "onnx: booleans, sums of many and PRelu on the GPU".
- [ ] **Step 2: Check every place that reads `Element` or `Data::F32`** for a mask that is taken for numbers, and numbers that are taken for a mask: `graph.rs`, `passes/shapes.rs`, `passes/fuse.rs`, `kernels/`, `session.rs`, `islands.rs`. A mask only ever holds 1 and 0: nothing but Compare, Not, Cast, a constant of booleans and what moves these may write one.
- [ ] **Step 3: Check the chain of Sum, Mean, Max and Min.** Its values between have no name of the file (`Table::unnamed`), so an error in one still has to name the node. 10,000 inputs of one Sum must neither panic nor take long to lower, and the inputs must broadcast among each other in any order: `[3,1]`, `[4]`, `[2,1,1]`.
- [ ] **Step 4: Run** `onnx_runner` (`booleans_are_moved_on_the_gpu`, `a_comparison_with_a_large_integer_stays_on_the_cpu`, `a_session_has_booleans_inside_only`, `a_single_boolean_stays_on_the_cpu`, `a_mask_is_read_by_all_that_takes_booleans`), `onnx_loops`, `onnx_suite`, `onnx_conformance` and the unit tests of `onnx::`. Expected: 542 cases all on the GPU.
- [ ] **Step 5: Add to `tests/onnx_runner.rs`** the sum of many, and run it:

```rust
/// Each joins two by two what it reads, in the shape that all have together.
#[test]
fn sums_of_many_inputs_of_many_shapes() {
    let given = [
        ("a", array(&[3, 1], &[1.0f32, 2.0, 3.0])),
        ("b", array(&[4], &[0.5f32, -0.5, 4.0, 8.0])),
        ("c", array(&[2, 1, 1], &[10.0f32, -20.0])),
    ];
    for op in ["Sum", "Mean", "Max", "Min"] {
        for count in [3, 7, 200] {
            let mut b = ModelBuilder::new(13);
            for (name, _) in &given {
                b.input_of(name, FLOAT, None);
            }
            b.output_of("y", 0, None);
            let inputs: Vec<&str> = (0..count).map(|i| given[i % 3].0).collect();
            b.node(op, &inputs, &["y"], &[]);
            expect(&b, &given, "G");
        }
    }
}
```

- [ ] **Step 6: Format and commit** as "onnx: tests of a sum of many inputs".

### Task 3: Reductions, ArgMax, ArgMin and LogSoftmax

**Files:**
- Modify: `src/onnx/graph.rs`, `src/onnx/kernels/reduce.rs`, `src/onnx/kernels/mod.rs`, `src/onnx/kernels/functions.rs`, `src/onnx/passes/shapes.rs`, `src/onnx/stretch.rs`
- Test: `tests/onnx_runner.rs`, `tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `LOG1P` of Task 1's `functions.rs`; `axes_are_an_input(op, opset)`, which is there.
- Produces: `Reduction::{Min, Sum, Product, L1, SumOfSquares, LogSum, LogSumExp}` and `Reduction::of(name)`; `Op::Arg { axis, largest, last, keep }` (writes `Element::I32`, int64 in the model); `Op::Softmax { axis, to_end, log }`.

LogSoftmax is not the log of a Softmax. Where one value is far above the others the sum is 1 and a little, and the little is the answer. So the largest is left out of the sum, once:

```wgsl
y[first + k * STRIDE] = x[first + k * STRIDE] - top - log1p_of(acc);
```

Without that, 4 cases of the suite gave 0 instead of -3.05e-8.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 6b2c092`. Its subject stays: "onnx: reductions, ArgMax, ArgMin and LogSoftmax on the GPU".
- [ ] **Step 2: Check the sums for long lines.** ReduceSum, ReduceL1, ReduceSumSquare and ReduceLogSum go through the `sum` that ReduceMean uses, which adds in parts. Check that LogSumExp and LogSoftmax do too, as its parts of 1024 keep a million equal values within 2.1e-5 on WARP, where one running sum would lose a hundredth. ReduceProd has one loop: its error grows with the length, as it does on the CPU in f32.
- [ ] **Step 3: Check the limits** on the work of one thread (`kernels/mod.rs`, "a ReduceSum block", "an ArgMax line"): a line too long must be an error of the node in a `Session`, and a node on the CPU in a `Runner`, as for ReduceMean.
- [ ] **Step 4: Run** `onnx_runner`, `onnx_suite`, `onnx_loops` and the unit tests of `onnx::`. Expected: 692 cases all on the GPU.
- [ ] **Step 5: Add to `tests/onnx_runner.rs`** the numbers of Step 2 and a line of equal values, and run it:

```rust
/// Long lines keep their digits, and of equal values the first or the last is taken.
#[test]
fn long_lines_reduced_on_the_gpu() {
    const LENGTH: usize = 1_000_000;
    let given = [("x", array(&[1, LENGTH], &vec![0.1f32; LENGTH]))];
    let cases: [(&str, &[Attr], f64); 4] = [
        ("ReduceSum", &[], 1e5),
        ("ReduceL1", &[], 1e5),
        ("ReduceSumSquare", &[], 1e4),
        ("ReduceLogSumExp", &[], 0.1 + (LENGTH as f64).ln()),
    ];
    for device in devices() {
        for (op, attributes, wanted) in &cases {
            let mut b = ModelBuilder::new(18);
            b.input_of("x", FLOAT, None).output_of("y", 0, None);
            b.ints("last", &[1], &[1]);
            b.node(op, &["x", "last"], &["y"], attributes);
            let runner = on(&b, &device);
            let y = runner.run(&given).unwrap();
            let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap()[0];
            // One thread walks at most 2^20 values: more would go to the CPU.
            assert_eq!(places(&runner), "G", "{op}");
            assert!((f64::from(y) / wanted - 1.0).abs() < 1e-4, "{op}: {y}, not {wanted}");
        }
    }
    for (last, wanted) in [(0, 0), (1, LENGTH as i64 - 1)] {
        let mut b = ModelBuilder::new(13);
        b.input_of("x", FLOAT, None).output_of("y", 0, None);
        b.node("ArgMax", &["x"], &["y"], &[Attr::Int("axis", 1), Attr::Int("select_last_index", last)]);
        for device in devices() {
            let y = on(&b, &device).run(&given).unwrap();
            assert_eq!(y[0].1.array().unwrap().to_vec::<i64>().unwrap(), [wanted]);
        }
    }
}
```

- [ ] **Step 6: Format and commit** as "onnx: tests of long lines".

### Task 4: Random graphs, the browser, documentation, other platforms

**Files:**
- Modify: `tests/onnx_runner.rs` (`Mixed::grow`), `js/test/onnx_tests.js`, `src/onnx/mod.rs` (module documentation), `crates/compushady/README.md`, `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md`

**Interfaces:**
- Consumes: all of the tasks before.
- Produces: nothing for others.

- [ ] **Step 1: Apply the draft:** `git cherry-pick fa4e784`, reworded to "onnx: random graphs and the browser's tests with the new operators of the GPU". Run `random_graphs_are_the_same_on_the_gpu`, and once with 2,000 graphs instead of 60 (a local change, not committed).
- [ ] **Step 2: The documentation in `src/onnx/mod.rs`:**
  - "Supported": the 48 operators go in, and a line for comparisons and booleans: "comparisons and booleans: Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not. A model has no booleans as inputs or outputs, only between its nodes".
  - "Integers": comparisons and Cast to and from bool take them too; ArgMax and ArgMin make them.
  - "Computed when the session is built": "An Equal of a tensor the model computes is unsupported" goes away, and so does the condition of a Where. That of an If stays.
  - "A model of any shape": the 48 leave the list of what runs "on the CPU alone". A new line says that a single boolean made of values from before stays on the CPU, and why.
  - Every link and example still builds: `cargo doc -p compushady --features onnx --no-deps` and the documentation tests of `onnx`.
- [ ] **Step 3: The same lists in `crates/compushady/README.md`.** Search for "ReduceMean" and "booleans" in the README files, `js/onnx.d.ts` and the Python package, and correct each that is out of date.
- [ ] **Step 4: The spec:** the row of step 15 and "What part 3 of step 11 leaves for step 15" (Gelu and Swish are done, the masks of an Attention are not), the number of operators without a GPU version, the size of the browser file (Step 5) and the times above. Leave the rest of the list of operators that stay on the CPU as the next part of step 15.
- [ ] **Step 5: The browser.** `node js/build.mjs`, then both backends and both layers, side by side:

```bash
python scripts/test_web.py --adapter swiftshader --layer js --no-build --timeout 550 --onnx-suite X:/claude-onnx-cases9 --onnx-cases X:/claude-onnx-cases8
python scripts/test_web.py --adapter swiftshader --layer js --backend webgl2 --no-build --timeout 550 --onnx-suite X:/claude-onnx-cases9 --onnx-cases X:/claude-onnx-cases8
python scripts/test_web.py --adapter swiftshader --layer rust
python scripts/test_web.py --adapter swiftshader --layer rust --backend webgl2
```

Expected: 1792, 1792 and 692 on WebGPU, 1792, 1792 and 0 on WebGL2. Chrome is in `third_party/chrome-for-testing` of the main checkout: copy it, do not download it again. Measure the size as the spec does, with gzip -9.

- [ ] **Step 6: Linux and the Mac,** with the whole tree: `onnx`, `onnx_runner`, `onnx_loops`, `onnx_suite`, `onnx_conformance`, on Linux also with `COMPUSHADY_TEST_DEBUG=1`. Expected: 692 by name on "AMD Radeon RX 6650 XT" and "Apple M2 Pro", and no `VUID`. The GTX 1070 Ti only if `nvidia-smi` works again: do not restart the box. If it does not, say in the report that the card was not tested.
- [ ] **Step 7: Models that worked before.** The timing of Conv, pointwise Conv, MaxPool and Add on the RX 6650 XT against `7e87d5c`, each in a target folder of its own, 7 rounds taken in turn. No change above 5% that repeats: the kernels of these should be the same text as before. Check that first, as it needs no quiet machine: print the WGSL of a Conv with Relu at both commits and compare.
- [ ] **Step 8: Format and commit** as "onnx: the new operators of the GPU in the documentation".

---

## After this plan

Step 15 goes on with what needs kernels of its own: the masks of an Attention, Tile, Trilu, DepthToSpace, CumSum, GatherElements, ScatterElements and ScatterND, TopK. Step 11, part 5 (GridSample, NonMaxSuppression, DFT, RNN, GRU, LSTM, the other pools, RoiAlign, DeformConv) is independent of it.
